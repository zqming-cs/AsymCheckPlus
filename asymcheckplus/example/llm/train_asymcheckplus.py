import argparse
from contextlib import nullcontext
import json
import math
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torch.utils.data.distributed import DistributedSampler

import deepspeed
from deepspeed import init_distributed, zero

HOME = Path.home()
NLP = HOME / "dataset/nlp"
BERT_DATA = HOME / "workspace/project/bubblecheck/dear_pytorch/Espresso/byteps/torch/examples/BERT/dataset"
SIZES = {"small": (32, 128, 4, 2), "10b": (4096, 16384, 32, 49),
         "20b": (5120, 20480, 40, 64), "40b": (5120, 20480, 40, 128)}
LANGUAGE_MODEL_TASKS = {"gpt2": "causal_lm", "bloom": "causal_lm", "roberta": "masked_lm"}


class InjectedFailure(RuntimeError):
    pass


# Read and tokenize WikiText into fixed-length blocks.
def wikitext_blocks(path, tokenizer_path, length, examples, *, add_special_tokens=False):
    from pyarrow.parquet import ParquetFile
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_path, local_files_only=True)
    if tokenizer.eos_token_id is None or (add_special_tokens and tokenizer.bos_token_id is None):
        raise ValueError(f"Tokenizer is missing the sequence boundary tokens: {tokenizer_path}")
    block_length = length - 2 if add_special_tokens else length
    buffers, blocks = [], []
    shards = sorted(path.glob("train-*.parquet")) if path.is_dir() else [path]
    for shard in shards:
        for batch in ParquetFile(shard).iter_batches(batch_size=32, columns=["text"]):
            inputs = [text for text in batch.column(0).to_pylist() if text.strip()]
            for ids in tokenizer(inputs, add_special_tokens=False, verbose=False)["input_ids"] if inputs else ():
                buffers.extend(ids)
                buffers.append(tokenizer.eos_token_id)
            count = min(len(buffers) // block_length, examples - len(blocks))
            blocks.extend(buffers[offset:offset + block_length] for offset in range(0, count * block_length, block_length))
            del buffers[:count * block_length]
            if len(blocks) == examples:
                if add_special_tokens:
                    blocks = [[tokenizer.bos_token_id, *block, tokenizer.eos_token_id] for block in blocks]
                return torch.tensor(blocks, dtype=torch.long), tokenizer
    raise ValueError(f"WikiText contains fewer than {examples} training sequences in {path}")


class MaskedText(Dataset):
    # Find the tokens that can be masked for RoBERTa.
    def __init__(self, blocks, tokenizer, probability, seed):
        if tokenizer.mask_token_id is None:
            raise ValueError("RoBERTa needs a tokenizer with a mask token")
        self.blocks = blocks
        self.eligible = ~torch.isin(blocks, torch.tensor(tokenizer.all_special_ids))
        if not self.eligible.any(dim=1).all():
            raise ValueError("A RoBERTa sequence has no text tokens to mask")
        self.mask_token_id = tokenizer.mask_token_id
        self.vocabulary = len(tokenizer)
        self.probability = probability
        self.seed = seed
        self.epoch = 0

    # Return the number of token blocks.
    def __len__(self):
        return len(self.blocks)

    # Mask tokens reproducibly for this epoch and sample.
    def __getitem__(self, index):
        ids, eligible = self.blocks[index], self.eligible[index]
        # Replaying the same epoch and sample after recovery gives the same mask.
        generator = torch.Generator().manual_seed(self.seed + self.epoch * len(self) + index)
        selected = eligible & (torch.rand(ids.shape, generator=generator) < self.probability)
        if not selected.any():
            positions = eligible.nonzero(as_tuple=True)[0]
            selected[positions[torch.randint(len(positions), (), generator=generator)]] = True
        labels = ids.masked_fill(~selected, -100)
        choice = torch.rand(ids.shape, generator=generator)
        inputs = ids.masked_fill(selected & (choice < 0.8), self.mask_token_id)
        replace = selected & (choice >= 0.8) & (choice < 0.9)
        inputs[replace] = torch.randint(self.vocabulary, (int(replace.sum()),), generator=generator)
        return inputs, labels


# Build BERT inputs and answer positions from SQuAD.
def squad_dataset(path, vocabulary, length, examples):
    from tokenizers import BertWordPieceTokenizer

    tokenizer = BertWordPieceTokenizer(str(vocabulary), lowercase=True)
    tokenizer.enable_truncation(max_length=length, strategy="only_second", stride=min(32, length // 4))
    tokenizer.enable_padding(length=length)
    data = json.loads(path.read_text(encoding="utf-8"))["data"]
    rows = []
    for article in data:
        for paragraph in article["paragraphs"]:
            for question in paragraph["qas"]:
                if not question["answers"]:
                    continue
                found = tokenizer.encode(question["question"], paragraph["context"])
                answer = question["answers"][0]
                start = answer["answer_start"]
                end = start + len(answer["text"])
                for encoding in (found, *found.overflowing):
                    positions = [i for i, sequence in enumerate(encoding.sequence_ids) if sequence == 1]
                    if not positions or start < encoding.offsets[positions[0]][0] or end > encoding.offsets[positions[-1]][1]:
                        continue
                    span = [i for i in positions if encoding.offsets[i][0] < end and encoding.offsets[i][1] > start]
                    if span:
                        rows.append((encoding.ids, encoding.type_ids, encoding.attention_mask, span[0], span[-1]))
                    if len(rows) == examples:
                        return TensorDataset(*(torch.tensor(values, dtype=torch.long) for values in zip(*rows))), tokenizer.get_vocab_size()
    raise ValueError(f"SQuAD contains fewer than {examples} labeled windows in {path}")


# Build the requested model with the selected size.
def build_model(model, vocabulary, args, config, tokenizer=None):
    width, intermediate, heads, layers = SIZES[args.size]
    if model == "bloom" and args.size == "10b":
        layers = 45  # BLOOM's larger vocabulary needs more embedding parameters.
    with zero.Init(config_dict_or_path=config) if args.size != "small" else nullcontext():
        if model == "gpt2":
            from transformers import GPT2Config, GPT2LMHeadModel

            return GPT2LMHeadModel(GPT2Config(
                vocab_size=vocabulary, n_embd=width, n_inner=intermediate, n_head=heads,
                n_layer=layers, n_positions=max(1024, args.sequence_length), use_cache=False,
                resid_pdrop=0.0, embd_pdrop=0.0, attn_pdrop=0.0,
            ))
        if model == "bloom":
            from transformers import BloomConfig, BloomForCausalLM

            return BloomForCausalLM(BloomConfig(
                vocab_size=vocabulary, hidden_size=width, n_layer=layers, n_head=heads,
                hidden_dropout=0.0, attention_dropout=0.0, use_cache=False,
                bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            ))
        if model == "roberta":
            from transformers import RobertaConfig, RobertaForMaskedLM

            return RobertaForMaskedLM(RobertaConfig(
                vocab_size=vocabulary, hidden_size=width, intermediate_size=intermediate,
                num_hidden_layers=layers, num_attention_heads=heads, type_vocab_size=1,
                max_position_embeddings=max(514, args.sequence_length + tokenizer.pad_token_id + 1),
                hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
                bos_token_id=tokenizer.bos_token_id, eos_token_id=tokenizer.eos_token_id,
                pad_token_id=tokenizer.pad_token_id,
            ))
        from modeling import BertConfig, BertForQuestionAnswering

        model = BertForQuestionAnswering(BertConfig(
            vocabulary, hidden_size=width, intermediate_size=intermediate, num_attention_heads=heads,
            num_hidden_layers=layers, max_position_embeddings=max(512, args.sequence_length),
            hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
        ))
        for parameter in model.bert.pooler.parameters():
            parameter.requires_grad_(False)
        return model


# Run the model with the inputs and labels for its training task.
def loss_for_batch(model, engine, batch):
    tensors = tuple(tensor.to(engine.device, non_blocking=True) for tensor in batch)
    if model in ("gpt2", "bloom"):
        ids, = tensors
        return engine(input_ids=ids, labels=ids).loss
    if model == "roberta":
        ids, labels = tensors
        return engine(input_ids=ids, labels=labels).loss
    ids, types, mask, start, end = tensors
    start_logits, end_logits = engine(ids, types, mask)
    return (F.cross_entropy(start_logits.float(), start) + F.cross_entropy(end_logits.float(), end)) / 2


# Read and validate the training and checkpoint options.
def arguments():
    parser = argparse.ArgumentParser(description="Train BERT on SQuAD or GPT2, BLOOM, and RoBERTa on WikiText-103.")
    parser.add_argument("--model", choices=("bert", "gpt2", "bloom", "roberta"), help=argparse.SUPPRESS)
    method = parser.add_mutually_exclusive_group()
    method.add_argument("--method", choices=("baseline", "base", "naive", "async", "asymcheck", "asymcheckplus"))
    method.add_argument("--asymcheck", dest="method", action="store_const", const="asymcheck", help=argparse.SUPPRESS)
    method.add_argument("--asymcheckplus", dest="method", action="store_const", const="asymcheckplus",
                        help=argparse.SUPPRESS)
    parser.set_defaults(method="asymcheckplus")
    parser.add_argument("--size", choices=SIZES, default="small",
                        help="Use small for a quick run with a two-layer model.")
    parser.add_argument("--steps", type=int)
    parser.add_argument("--examples", type=int, default=64)
    parser.add_argument("--sequence-length", type=int, default=128)
    parser.add_argument("--micro-batch", type=int, default=1)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=1)
    parser.add_argument("--interval", type=int)
    parser.add_argument("--profile-steps", type=int,
                        help="Optimizer steps to profile before checkpointing (default: 100 for AsymCheck+).")
    parser.add_argument("--snapshot-policy", choices=("adaptive", "mixed"), default="mixed")
    parser.add_argument("--sparsity-observations", type=int, default=65)
    parser.add_argument("--bandwidth-backend", choices=("auto", "dcgm", "nvml"), default="auto")
    parser.add_argument("--bandwidth-period-ms", type=float, default=10)
    parser.add_argument("--dcgm-host", default="auto")
    parser.add_argument("--profile-only", action="store_true", help="Measure communication gaps without saving checkpoints.")
    parser.add_argument("--trace-snapshot", action="store_true", help="Save a CUDA trace of the first snapshot.")
    parser.add_argument("--write-batch-kib", type=int, help="Use a fixed write batch size in KiB for comparison.")
    parser.add_argument("--prefetch-elements", type=int, default=1_000_000)
    parser.add_argument("--max-reuse-distance", type=int, default=1_000_000_000)
    parser.add_argument("--workers", type=int, default=32)
    parser.add_argument("--density", type=float, default=0.01)
    parser.add_argument("--anchor-every", type=int)
    parser.add_argument("--compression-min-bytes", type=int, help="Try compression on partitions of at least this many bytes.")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--run-name", default="train")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--fail-at", type=int, help="Stop after this optimizer step to test recovery.")
    parser.add_argument("--wikitext", type=Path, default=NLP / "salesforce-wikitext/wikitext-103-raw-v1")
    parser.add_argument("--gpt2-tokenizer", type=Path, default=NLP / "openai-community/gpt2")
    parser.add_argument("--bloom-tokenizer", type=Path, default=NLP / "bigscience/bloom-560m")
    parser.add_argument("--roberta-tokenizer", type=Path, default=NLP / "FacebookAI/roberta-base")
    parser.add_argument("--mlm-probability", type=float, default=0.15,
                        help="Fraction of RoBERTa text tokens to select for masking.")
    parser.add_argument("--squad", type=Path, default=BERT_DATA / "squad/v1.1/train-v1.1.json")
    parser.add_argument("--bert-vocab", type=Path, default=BERT_DATA / "vocab.txt")
    args = parser.parse_args()
    plus = args.method == "asymcheckplus"
    args.profile_steps = args.profile_steps if args.profile_steps is not None else (100 if plus else 10)
    args.steps = args.steps if args.steps is not None else (args.profile_steps + args.sparsity_observations + 8 if plus else 12)
    args.interval = args.interval if args.interval is not None else (1 if plus else 2)
    args.anchor_every = args.anchor_every if args.anchor_every is not None else (128 if plus else 8)
    if plus and args.snapshot_policy == "mixed" and args.interval != 1:
        parser.error("Mixed snapshots need --interval 1")
    if args.sparsity_observations < 3 or args.bandwidth_period_ms <= 0:
        parser.error("Use at least three sparsity observations and a positive bandwidth sampling period")
    if min(args.steps, args.examples, args.micro_batch, args.profile_steps, args.workers,
           args.interval, args.gradient_accumulation_steps) < 1:
        parser.error("Step, example, profile, batch, worker and interval counts must be positive")
    if not 32 <= args.sequence_length <= 512 or not 0 < args.density <= 1:
        parser.error("Use a sequence length of 32–512 and a density in (0, 1]")
    if not 0 < args.mlm_probability <= 1:
        parser.error("--mlm-probability must be in (0, 1]")
    if args.method not in ("asymcheck", "asymcheckplus") and (args.resume or args.fail_at or args.profile_only):
        parser.error("Recovery, failure injection and hook profiling require AsymCheck or AsymCheck+")
    if args.write_batch_kib is not None and not 1 <= args.write_batch_kib <= 65536:
        parser.error("--write-batch-kib must be in [1, 65536]")
    if args.profile_only and (args.resume or args.fail_at):
        parser.error("--profile-only requires uninterrupted training")
    if min(args.prefetch_elements, args.max_reuse_distance) < 0:
        parser.error("Prefetch elements and maximum reuse distance must be nonnegative")
    if Path(args.run_name).name != args.run_name or args.run_name in ("", "..", "."):
        parser.error("--run-name must be a file name")
    return args


# Run training and write results for the current rank.
def main(model_name=None):
    args = arguments()
    model_name = model_name or args.model
    if model_name is None:
        raise ValueError("Choose a model through the Example launcher")
    if model_name == "bert":
        sys.path.insert(0, str(Path(__file__).resolve().parent / "bert"))
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    init_distributed(dist_backend="nccl")
    rank, world = dist.get_rank(), dist.get_world_size()
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    np.random.seed(args.seed)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    report_path = args.output / f"{args.run_name}-rank{rank}.json"
    if report_path.exists():
        raise FileExistsError(report_path)

    tokenizer = None
    if model_name == "bert":
        dataset, vocabulary = squad_dataset(args.squad, args.bert_vocab, args.sequence_length, args.examples)
    else:
        tokenizer_path = getattr(args, f"{model_name}_tokenizer")
        masked = model_name == "roberta"
        blocks, tokenizer = wikitext_blocks(
            args.wikitext, tokenizer_path, args.sequence_length, args.examples, add_special_tokens=masked,
        )
        dataset = MaskedText(blocks, tokenizer, args.mlm_probability, args.seed) if masked else TensorDataset(blocks)
        vocabulary = len(tokenizer)
    sampler = DistributedSampler(dataset, num_replicas=world, rank=rank, seed=args.seed)
    loader = DataLoader(dataset, sampler=sampler, batch_size=args.micro_batch)
    config = {
        "train_micro_batch_size_per_gpu": args.micro_batch,
        "gradient_accumulation_steps": args.gradient_accumulation_steps,
        "bf16": {"enabled": True},
        "steps_per_print": 100,
        "optimizer": {"type": "AdamW", "params": {"torch_adam": True, "lr": 1e-4}},
        "zero_optimization": {"stage": 3, "overlap_comm": True, "stage3_param_persistence_threshold": 0,
                              "reduce_bucket_size": 1_000_000, "stage3_prefetch_bucket_size": args.prefetch_elements,
                              "stage3_max_reuse_distance": args.max_reuse_distance},
    }
    model = build_model(model_name, vocabulary, args, config, tokenizer)
    parameters = sum(int(getattr(p, "ds_numel", p.numel())) for p in model.parameters())
    parameters_for_optimizer = [p for p in model.parameters() if p.requires_grad]
    engine_options = dict(model=model, model_parameters=parameters_for_optimizer,
                          config=config, dist_init_required=False)
    if args.method == "baseline":
        runtime_package = deepspeed
        engine, _, _, _ = runtime_package.initialize(**engine_options)
    elif args.method == "asymcheck":
        import asymcheck_lib

        runtime_package = asymcheck_lib
        engine, _, _, _ = runtime_package.initialize(**engine_options)
    else:
        import asymcheckplus_lib

        runtime_package = asymcheckplus_lib
        engine, _, _, _ = runtime_package.initialize(**engine_options, variant=args.method)
    if args.method == "async":
        from asymcheckplus_lib.checkpoint_state import capture_state

    engine.train()
    checkpoint = None
    if args.method in ("asymcheck", "asymcheckplus"):
        checkpoint_root = args.output / ("profiles" if args.profile_only else "checkpoints")
        if not args.resume and any(checkpoint_root.glob("step-*")):
            raise FileExistsError(f"Use a fresh output directory or --resume: {checkpoint_root}")
        profile_steps = min(args.profile_steps, args.steps - int(engine.global_steps))
        plus_options = {}
        if args.method == "asymcheckplus":
            plus_options = dict(snapshot_policy=args.snapshot_policy, sparsity_observations=args.sparsity_observations,
                                bandwidth_backend=args.bandwidth_backend, bandwidth_period_ms=args.bandwidth_period_ms,
                                dcgm_host=args.dcgm_host)
        checkpoint = engine.enable_checkpoints(
            checkpoint_root, interval=args.interval, warmup=profile_steps, workers=args.workers,
            ratio=args.density, anchor_every=args.anchor_every,
            compression_min_bytes=args.compression_min_bytes, resume=args.resume,
            profile_only=args.profile_only, trace_snapshot=args.trace_snapshot,
            write_batch_bytes=args.write_batch_kib * 1024 if args.write_batch_kib else None, **plus_options,
        )
    start_cursor = checkpoint.cursor if checkpoint is not None else 0
    initial_step = engine.global_steps
    if engine.global_steps >= args.steps:
        raise ValueError("The requested final step must follow the restored optimizer step")
    if checkpoint is not None:
        checkpoint.warmup = min(checkpoint.warmup, args.steps - engine.global_steps)
    rows = []
    legacy_checkpoints = []
    injected = None
    cursor = start_cursor
    start_epoch, skip = divmod(start_cursor, len(loader))
    begin = None
    step_loss = 0.0
    epoch_boundary = False
    try:
        epoch = start_epoch
        while engine.global_steps < args.steps:
            sampler.set_epoch(epoch)
            if isinstance(dataset, MaskedText):
                dataset.epoch = epoch
            for index, batch in enumerate(loader):
                if epoch == start_epoch and index < skip:
                    continue
                if begin is None:
                    begin = time.perf_counter()
                step_before = engine.global_steps
                loss = loss_for_batch(model_name, engine, batch)
                engine.backward(loss)
                engine.step()
                cursor += 1
                loss_value = float(loss.detach())
                torch.cuda.synchronize(engine.device)
                if not math.isfinite(loss_value):
                    raise RuntimeError(f"Non-finite loss at optimizer step {engine.global_steps}")
                step_loss += loss_value
                epoch_boundary |= index + 1 == len(loader)
                if engine.global_steps == step_before:
                    continue
                loss_value = step_loss / args.gradient_accumulation_steps
                if args.fail_at == engine.global_steps:
                    rows.append({"step": engine.global_steps, "loss": loss_value, "seconds": time.perf_counter() - begin})
                    raise InjectedFailure(f"Injected training failure after optimizer step {engine.global_steps}")
                if checkpoint is not None:
                    checkpoint.after_update(cursor, anchor=epoch_boundary)
                elif args.method != "baseline" and engine.global_steps % args.interval == 0:
                    step = engine.global_steps
                    path = args.output / "checkpoints" / f"step-{step:09d}"
                    if args.method == "async":
                        path.mkdir(parents=True, exist_ok=True)
                        state = capture_state(engine, cursor)
                        tensors = [tensor.to("cpu", copy=True) for tensor in state.tensors]
                        engine._process_checkpoint_in_memory(
                            {"tree": state.tree}, {"tensors": tensors, "specs": state.specs},
                            0, path / f"rank-{rank:05d}.pt",
                        )
                    else:
                        engine.save_checkpoint(str(path.parent), tag=path.name, client_state={"cursor": cursor})
                    legacy_checkpoints.append({"step": step, "path": str(path)})
                rows.append({"step": engine.global_steps, "loss": loss_value, "seconds": time.perf_counter() - begin})
                begin = None
                step_loss = 0.0
                epoch_boundary = False
                if engine.global_steps >= args.steps:
                    break
            epoch += 1
    except InjectedFailure as error:
        injected = error
        metrics = engine.finish_checkpoints(failed=True)
    except BaseException:
        if checkpoint is not None:
            engine.finish_checkpoints(failed=True)
        raise
    else:
        if checkpoint is not None:
            metrics = engine.finish_checkpoints()
        elif args.method == "baseline":
            metrics = {}
        else:
            metrics = {"checkpoints": legacy_checkpoints}
    finally:
        if args.method == "async":
            engine.stop_save_process()
    summary = {"model": model_name, "parameters": parameters, "method": args.method,
               "snapshot_policy": args.snapshot_policy if args.method == "asymcheckplus" else None,
               "model_class": type(engine.module).__name__,
               "training_task": LANGUAGE_MODEL_TASKS.get(model_name, "question_answering"),
               "rank": rank, "world_size": world, "trainer": str(Path(sys.argv[0]).resolve()),
               "training_pid": os.getpid(),
               "engine_class": f"{type(engine).__module__}.{type(engine).__name__}",
               "optimizer_class": f"{type(engine.optimizer).__module__}.{type(engine.optimizer).__name__}",
               "runtime_package": runtime_package.__name__,
               "runtime_package_file": runtime_package.__file__,
               "runtime_package_version": runtime_package.__version__,
               "parameter_offload_class": (f"{type(engine.optimizer.parameter_offload).__module__}."
                                           f"{type(engine.optimizer.parameter_offload).__name__}"),
               "configured_allgather_bucket_elements": engine.zero_allgather_bucket_size(),
               "configured_prefetch_elements": engine.zero_prefetch_bucket_size(),
               "configured_max_reuse_distance_elements": engine.zero_max_reuse_distance(),
               "profile_only": args.profile_only,
               "status": "injected_failure" if injected is not None else "complete",
               "initial_step": initial_step, "initial_cursor": start_cursor, "final_cursor": cursor,
               "gradient_accumulation_steps": args.gradient_accumulation_steps,
               "final_step": engine.global_steps, "iterations": rows, **metrics}
    report_path.write_text(json.dumps(summary, indent=2, allow_nan=False) + "\n")
    print(f"{model_name} {args.method} rank {rank}: {len(rows)} updates, "
          f"{len(metrics.get('checkpoints', []))} checkpoints, result {report_path}", flush=True)
    dist.destroy_process_group()
    if injected is not None:
        raise injected


if __name__ == "__main__":
    main()
