# AsymCheck

Train GPT2, BLOOM, and RoBERTa on WikiText-103, or BERT on SQuAD v1.1. Use `example/llm/run.sh` with `gpt2`, `bert`, `bloom`, or `roberta`. Each model can use AsymCheck or run with DeepSpeed without saving checkpoints.

## Install

Install the package in the Python environment you use for training. The commands below use `py314`.

```bash
"$HOME/miniconda3/envs/py314/bin/python" -m pip install --no-deps --no-build-isolation -e '/home/mzq/workspace/project/AsymCheckPlus'
```

For your own training script, use the same call you would use with DeepSpeed:

```python
import asymcheck_lib

engine, optimizer, train_loader, scheduler = asymcheck_lib.initialize(
    model=model, model_parameters=model.parameters(), config=deepspeed_config
)
```

Pass a config dictionary, a config file path, or `args.deepspeed_config`. For standard data-parallel ZeRO-3, this creates the engine in `engine_asym.py` and the optimizer in `stage3_asym.py`. Use `asymcheck_lib.zero.Init` if you want to split the model across GPUs while creating it.

To save checkpoints in your own loop, call `engine.enable_checkpoints(checkpoint_dir)`. After each optimizer step, call the checkpoint manager's `after_update(cursor)` with the input position. Call `engine.finish_checkpoints()` to wait for the remaining files to finish writing.

## Train and save a checkpoint

Each model's original shell script takes its original arguments and starts DeepSpeed on the configured hosts. Pass `--asymcheck` as the first argument to use the single-node trainer below, or run `example/llm/run.sh MODEL`. Set `HOSTFILE` to use a different host list for the original command.

```bash
cd '/home/mzq/workspace/project/AsymCheckPlus/asymcheck'
export ASYMCHECK_GPUS=2

# GPT2 without checkpointing.
bash ./example/llm/gpt2/run_clm_no_trainer_ds_gpt2_layer_10B_asym.sh --asymcheck --method baseline --steps 9 --output results/gpt2-baseline

# GPT2 with AsymCheck.
bash ./example/llm/gpt2/run_clm_no_trainer_ds_gpt2_layer_10B_asym.sh --asymcheck --steps 12 --output results/gpt2-asymcheck

# BLOOM and RoBERTa with AsymCheck.
./example/llm/run.sh bloom --steps 12 --output results/bloom-asymcheck
./example/llm/run.sh roberta --steps 12 --output results/roberta-asymcheck

# Stop BERT at step 7, then start a new process and resume.
./example/llm/run.sh bert --steps 9 --profile-steps 2 --fail-at 7 --run-name failure --output results/bert-failure
./example/llm/run.sh bert --steps 9 --resume --profile-steps 1 --run-name resume --output results/bert-failure
```

`--size small` is the default. It runs a two-layer model for a quick check. Use `--size 10b`, `--size 20b`, or `--size 40b` on hardware with enough GPU memory, host memory, and disk space. The tested versions are PyTorch 2.11 and DeepSpeed 0.19.6. Set `ASYMCHECK_PYTHON` to use a different Python executable.

BLOOM predicts the next token. RoBERTa predicts masked tokens and selects 15% of text tokens by default (`--mlm-probability`). The masks depend on the seed, epoch, and sample so that each replay uses the same inputs. Both models start from randomly initialized weights. The trainer reads the BLOOM tokenizer from `~/dataset/nlp/bigscience/bloom-560m` and the RoBERTa tokenizer from `~/dataset/nlp/FacebookAI/roberta-base`. Use `--bloom-tokenizer`, `--roberta-tokenizer`, or `--wikitext` to point to local copies on another machine.

By default, the trainer saves every two optimizer steps. It profiles the first ten steps by default. Set `--profile-steps` to shorten profiling for a small test. Resume with the same model, data settings, optimizer, and number of GPUs. All ranks need access to the same checkpoint directory. `--gradient-accumulation-steps 2` runs two micro-batches per optimizer step. The trace counts both micro-batches and uses the first one of each optimizer step to size snapshots.

## Select a training engine

Use the same Example and data settings for each method.

| Method | Engine and ZeRO-3 optimizer | Checkpoint |
| --- | --- | --- |
| `baseline` | DeepSpeed | Checkpointing disabled |
| `base` | `engine.py` and `stage3.py` | Full DeepSpeed checkpoint |
| `naive` | `engine_naive.py` and `stage3_naive.py` | Full DeepSpeed checkpoint |
| `async` | `engine_async.py` and `stage3_async.py` | Full state per rank, written by the background process |
| `asymcheck` | `AsymCheckEngine` and `AsymCheckZeroOptimizer` | Asymmetric snapshots and selective differential compression |

For example, `./example/llm/run.sh gpt2 --method async --steps 5 --output results/gpt2-async`. The model's original shell script takes the same options after `--asymcheck`. The shared Example uses `--resume` and `--fail-at` with the `asymcheck` method.

The original multi-node training scripts call `asymcheck_lib.initialize(variant="legacy_asym")`, which selects the original classes in `engine_asym.py` and `stage3_asym.py`.

## Measure communication gaps

DeepSpeed's forward and backward hooks mark when it requests parameters. The profiler uses GPU timestamps to measure the gap from the end of one All-Gather to the start of the next. The report gives the mean, coefficient of variation (CV), and sample count for each pair of buckets. It also reports the time with no NCCL work inside the gap. A single GPU uses phase timings because it has no inter-GPU All-Gather.

To measure gaps without saving checkpoints, run:

```bash
ASYMCHECK_GPUS=2 ./example/llm/run.sh gpt2 --profile-only --steps 10 --profile-steps 10 \
    --prefetch-elements 0 --max-reuse-distance 0 --output results/gpt2-communication
```

The two zero settings make both passes fetch parameters even when the small model fits in GPU memory. Use the intended training settings for a paper experiment. For a 200-step profile, set both `--steps` and `--profile-steps` to 200.

## Try checkpoint recovery on BLOOM or RoBERTa

Use a fresh output directory. Set `model=roberta` to run the same test with RoBERTa.

```bash
export ASYMCHECK_GPUS=2
model=bloom
out="results/${model}-recovery"
./example/llm/run.sh "$model" --size small --sequence-length 64 --steps 22 --profile-steps 10 \
    --prefetch-elements 0 --max-reuse-distance 0 --compression-min-bytes 4096 \
    --workers 4 --fail-at 19 --run-name failure --output "$out"
./example/llm/run.sh "$model" --size small --sequence-length 64 --steps 22 --profile-steps 1 \
    --prefetch-elements 0 --max-reuse-distance 0 --compression-min-bytes 4096 \
    --workers 4 --resume --run-name resume --output "$out"
```

The first command exits with an injected failure. Run the second command after it exits. The resume report shows the restored step and the length of the full-and-differential checkpoint chain.

## How checkpoints are saved

1. **Copy to CPU.** AsymCheck sizes partitions from the measured gaps and caps them using the shorter observed idle times and the measured pinned-copy bandwidth. A CUDA event orders each snapshot copy and the next parameter fetch. Any data that did not fit in the planned windows is copied before the next optimizer update.
2. **Compress selected partitions.** AsymCheck estimates compression and disk costs at startup. It compresses a partition when compression plus the smaller write is estimated to take less time than a full write. CPU workers divide the partition into chunks and keep the largest 1% of the difference in each chunk, including the signs. Each difference uses the previous dense snapshot. Use `--compression-min-bytes 4096` to exercise compression on a small model or `--density 1` to save full checkpoints.
3. **Write batches.** The batch-size formula in Section 4.3 sets the target. `torch.cat()` combines pieces in two shared CPU buffers. A separate process per rank takes batches from a `torch.multiprocessing.Queue` and writes them while training and compression continue. The buffers use available space in `/dev/shm`. Before reusing the pinned snapshot buffers for another checkpoint, training waits for the current checkpoint to finish.
4. **Publish and restore.** Rank zero marks the checkpoint complete after all ranks have finished writing. Recovery loads the latest complete checkpoint and applies its differences in order. It restores the model, optimizer, random number state, and position in the data. The first checkpoint after a restart is full so the next difference has a dense reference. Full checkpoints are also saved periodically and at epoch boundaries.

Use `--trace-snapshot` to record a CUDA trace of the first snapshot. Use `--write-batch-kib` to compare a fixed batch size with the estimate from the paper. Reports include the batch size, write time, snapshot byte count, and copy budgets.

Each run writes a JSON report per rank with loss, communication timings, copy sizes, compressed bytes, write batches, the writer process ID, and the restored step. Chrome trace files are saved with the checkpoints or in the `profiles` folder when using `--profile-only`.
