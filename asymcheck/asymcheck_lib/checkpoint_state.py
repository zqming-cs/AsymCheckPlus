from collections import OrderedDict
from dataclasses import dataclass
import random

import numpy as np
import torch
import torch.distributed as dist


@dataclass
class State:
    tree: dict
    tensors: list
    specs: list


# Store tensor references separately from their metadata.
def _pack(value, tensors):
    if isinstance(value, torch.Tensor):
        index = len(tensors)
        tensors.append(value.detach().view(-1))
        return {"tensor": index, "shape": tuple(value.shape)}
    if isinstance(value, dict):
        return {"mapping": [(key, _pack(item, tensors)) for key, item in value.items()]}
    if isinstance(value, (list, tuple)):
        return {"sequence": [_pack(item, tensors) for item in value], "tuple": isinstance(value, tuple)}
    if isinstance(value, (str, int, float, bool, type(None))):
        return {"scalar": value}
    raise TypeError(f"Unsupported checkpoint metadata type {type(value).__name__}")


# Rebuild the saved state from metadata and loaded tensors.
def _unpack(node, tensors):
    if "tensor" in node:
        return tensors[node["tensor"]].view(node["shape"])
    if "mapping" in node:
        return {key: _unpack(value, tensors) for key, value in node["mapping"]}
    if "sequence" in node:
        values = [_unpack(item, tensors) for item in node["sequence"]]
        return tuple(values) if node["tuple"] else values
    return node["scalar"]


# Collect the local model shards and persistent buffers.
def _model_shards(engine):
    shards = OrderedDict()
    for name, parameter in engine.module.named_parameters():
        shards[name] = parameter.ds_tensor
    buffers = {}
    for prefix, module in engine.module.named_modules():
        for name, tensor in module.named_buffers(recurse=False):
            if name not in module._non_persistent_buffers_set:
                buffers[f"{prefix}.{name}" if prefix else name] = tensor
    return shards, buffers


# Capture the Python, NumPy, PyTorch, and CUDA random states.
def _rng_state(device):
    name, keys, position, gaussian, cached = np.random.get_state()
    return {
        "python": random.getstate(), "numpy": (name, keys.tolist(), position, gaussian, cached),
        # Keep the random number state separate from the tensors used for compression.
        "torch": torch.get_rng_state().tolist(), "cuda": torch.cuda.get_rng_state(device).tolist(),
    }


# Restore random state before replaying training.
def restore_rng(state, device):
    name, keys, position, gaussian, cached = state["numpy"]
    np.random.set_state((name, np.asarray(keys, dtype=np.uint32), position, gaussian, cached))
    random.setstate(state["python"])
    torch.set_rng_state(torch.tensor(state["torch"], dtype=torch.uint8))
    torch.cuda.set_rng_state(torch.tensor(state["cuda"], dtype=torch.uint8), device)


# Capture this rank's model and optimizer state at the same step.
def capture_state(engine, cursor):
    optimizer = engine.optimizer
    state = optimizer.state_dict()
    state["zero_stage"] = int(state["zero_stage"])
    state["loss_scaler"] = vars(state["loss_scaler"]).copy()
    shards, buffers = _model_shards(engine)
    tensors = []
    # Keep tensor references separate from the metadata used to restore them.
    tree = _pack({
        "optimizer": state, "shards": shards, "buffers": buffers, "cursor": cursor,
        "global_steps": engine.global_steps, "global_samples": engine.global_samples,
        "skipped_steps": engine.skipped_steps, "micro_steps": engine.micro_steps,
        "gradient_accumulation_steps": engine.gradient_accumulation_steps(),
        "scheduler": engine.lr_scheduler.state_dict() if engine.lr_scheduler is not None else None,
    }, tensors)
    tree["rng"] = _rng_state(engine.device)
    specs = [(str(t.dtype).removeprefix("torch."), t.numel()) for t in tensors]
    return State(tree, tensors, specs)


# Restore the saved model, optimizer, scheduler, and input position.
@torch.no_grad()
def restore_state(engine, tree, tensors):
    saved = _unpack(tree, tensors)
    accumulation = saved.get("gradient_accumulation_steps")
    if accumulation is not None and accumulation != engine.gradient_accumulation_steps():
        raise ValueError("Resume with the same gradient accumulation steps used to save the checkpoint")
    shards, buffers = _model_shards(engine)
    for current, loaded in ((shards, saved["shards"]), (buffers, saved["buffers"])):
        if list(current) != list(loaded):
            raise ValueError("Checkpoint model layout differs from the current model")
        for name, tensor in current.items():
            other = loaded[name]
            if tensor.shape != other.shape or tensor.dtype != other.dtype:
                raise ValueError(f"Checkpoint tensor shape or dtype differs for {name}")
    optimizer = engine.optimizer
    state = saved["optimizer"]
    partitions = state["fp32_flat_groups"]
    if [value.shape for value in partitions] != [value.shape for value in optimizer.fp32_partitioned_groups_flat]:
        raise ValueError("Checkpoint optimizer partition layout differs from the current layout")
    optimizer.loss_scaler.__dict__.update(state["loss_scaler"])
    state["loss_scaler"] = optimizer.loss_scaler
    local_rank = dist.get_rank(group=optimizer.dp_process_group)
    local_states = [None] * dist.get_world_size(group=optimizer.dp_process_group)
    local_states[local_rank] = state
    optimizer.load_state_dict(local_states, load_optimizer_states=True)
    # Get the model tensors again because restoring the optimizer can replace their storage.
    for current, loaded in zip(_model_shards(engine), (saved["shards"], saved["buffers"]), strict=True):
        for name, tensor in current.items():
            tensor.copy_(loaded[name])
    for name in ("global_steps", "global_samples", "skipped_steps", "micro_steps"):
        setattr(engine, name, saved[name])
    if saved["scheduler"] is not None:
        if engine.lr_scheduler is None:
            raise ValueError("Checkpoint contains a scheduler but the current engine does not")
        engine.lr_scheduler.load_state_dict(saved["scheduler"])
    torch.cuda.synchronize(engine.device)
    return saved["cursor"], tree["rng"]


# Check that the engine uses supported CUDA ZeRO-3 settings.
def check_supported_engine(engine):
    if engine.zero_optimization_stage() != 3 or engine.device.type != "cuda":
        raise ValueError("AsymCheck requires a CUDA DeepSpeed ZeRO-3 engine")
    optimizer = engine.optimizer
    if (getattr(optimizer, "swap_optimizer", False) or getattr(optimizer, "offload_optimizer", False)
            or getattr(optimizer, "offload_param", False) or getattr(optimizer, "elastic_checkpoint", False)
            or dist.get_world_size(optimizer.dp_process_group) != dist.get_world_size()):
        raise ValueError("AsymCheck supports resident ZeRO-3 data-parallel shards and same-topology recovery")
    if not isinstance(optimizer.optimizer, (torch.optim.Adam, torch.optim.AdamW)):
        raise ValueError("Use the torch Adam or AdamW optimizer for AsymCheck")
