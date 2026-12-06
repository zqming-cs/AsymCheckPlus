# Copyright (c) Microsoft Corporation.
# SPDX-License-Identifier: Apache-2.0
from importlib import import_module
from os import PathLike, fspath

import deepspeed
from deepspeed.constants import TORCH_DISTRIBUTED_DEFAULT_PORT
from deepspeed.runtime.tensor_parallel.init_utils import load_ds_config

from .asymcheckpoint import AsymCheckpoint
from .checkpoint_plus import AsymCheckPlusCheckpoint

init_distributed = deepspeed.init_distributed
add_config_arguments = deepspeed.add_config_arguments
zero = deepspeed.zero
__version__ = "2.0"

LEGACY_ENGINES = {
    "base": ".engine",
    "naive": ".engine_naive",
    "async": ".engine_async",
    "legacy_asym": ".engine_asym",
}


# Create the selected Engine and ZeRO-3 optimizer.
def initialize(
    args=None,
    model=None,
    optimizer=None,
    model_parameters=None,
    training_data=None,
    lr_scheduler=None,
    distributed_port=TORCH_DISTRIBUTED_DEFAULT_PORT,
    mpu=None,
    dist_init_required=None,
    collate_fn=None,
    config=None,
    mesh_param=None,
    config_params=None,
    *,
    variant="asymcheckplus",
):
    if variant not in ("asymcheck", "asymcheckplus") and variant not in LEGACY_ENGINES:
        raise ValueError(f"Unknown AsymCheck engine variant: {variant}")
    supplied = config if config is not None else config_params
    arg_config = getattr(args, "deepspeed_config", None)
    legacy_config = getattr(args, "deepscale_config", None)
    if arg_config is not None and legacy_config is not None:
        raise ValueError("Specify one DeepSpeed configuration")
    if arg_config is None:
        arg_config = legacy_config
    if supplied is not None and arg_config is not None:
        raise ValueError("Specify config or args.deepspeed_config once")
    original = supplied if supplied is not None else arg_config
    if isinstance(original, PathLike):
        original = fspath(original)
    if original is None:
        raise ValueError("AsymCheck requires config or args.deepspeed_config")
    settings = original if isinstance(original, dict) else load_ds_config(original)
    zero_options = settings.get("zero_optimization", {})
    stage = zero_options.get("stage", 0) if isinstance(zero_options, dict) else 0
    uses_parallel_mesh = (mesh_param is not None or mpu is not None
                          or "sequence_parallel_size" in settings
                          or settings.get("tensor_parallel", {}).get("autotp_size", 0) > 0)
    if stage != 3 or uses_parallel_mesh or settings.get("hybrid_engine", {}).get("enabled", False):
        if variant != "asymcheck":
            raise ValueError(f"The {variant} engine requires standard data-parallel ZeRO-3")
        return deepspeed.initialize(
            args=args, model=model, optimizer=optimizer, model_parameters=model_parameters,
            training_data=training_data, lr_scheduler=lr_scheduler, distributed_port=distributed_port,
            mpu=mpu, dist_init_required=dist_init_required, collate_fn=collate_fn,
            config=supplied, mesh_param=mesh_param,
        )

    zero.partition_parameters.shutdown_init_context()
    try:
        init_distributed(
            dist_backend=deepspeed.get_accelerator().communication_backend_name(),
            distributed_port=distributed_port, dist_init_required=dist_init_required,
        )
        options = dict(model=model, args=args, model_parameters=model_parameters, optimizer=optimizer,
                       lr_scheduler=lr_scheduler, training_data=training_data, collate_fn=collate_fn,
                       config=settings)
        if variant in ("asymcheck", "asymcheckplus"):
            from .engine_asym import initialize_asymcheck

            engine = initialize_asymcheck(**options, plus=variant == "asymcheckplus")
        else:
            from .legacy_runtime import LegacyDeepSpeedConfig

            engine_class = import_module(LEGACY_ENGINES[variant], __package__).DeepSpeedEngine
            config_class = LegacyDeepSpeedConfig(settings)
            deepspeed.set_optimizer_flags(config_class, model)
            engine = engine_class(**options, config_class=config_class, dist_init_required=False)
    finally:
        zero.partition_parameters.restore_init_context()
    return engine, engine.optimizer, engine.training_dataloader, engine.lr_scheduler


# Use DeepSpeed for public attributes this package does not define.
def __getattr__(name):
    return getattr(deepspeed, name)
