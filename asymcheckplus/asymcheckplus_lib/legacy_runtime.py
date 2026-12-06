from deepspeed.runtime.checkpoint_engine.checkpoint_engine import CheckpointCommitInfo
from deepspeed.runtime.checkpoint_engine.torch_checkpoint_engine import TorchCheckpointEngine as RuntimeTorchCheckpointEngine
from deepspeed.runtime.config import DeepSpeedConfig


class LegacyDeepSpeedConfig(DeepSpeedConfig):
    # Expose the precision settings expected by the original engines.
    def __init__(self, settings):
        super().__init__(settings)
        fp16 = self.float16_config
        self.fp16_enabled = fp16.enabled
        self.bfloat16_enabled = self.bfloat16_config.enabled
        self.fp16_auto_cast = fp16.auto_cast
        self.fp16_master_weights_and_gradients = fp16.fp16_master_weights_and_grads
        self.loss_scale = fp16.loss_scale
        self.initial_dynamic_scale = fp16.initial_dynamic_scale()
        self.dynamic_loss_scale_args = fp16.dynamic_loss_scale_args()
        if self.steps_per_print is None:
            self.steps_per_print = 100


class TorchCheckpointEngine(RuntimeTorchCheckpointEngine):

    # Convert an old tag string before starting a checkpoint.
    def create(self, info):
        if isinstance(info, str):
            info = CheckpointCommitInfo(tag=info, save_dir="", save_latest=False)
        return super().create(info)

    # Convert an old tag string before committing a checkpoint.
    def commit(self, info):
        if isinstance(info, str):
            info = CheckpointCommitInfo(tag=info, save_dir="", save_latest=False)
        return super().commit(info)
