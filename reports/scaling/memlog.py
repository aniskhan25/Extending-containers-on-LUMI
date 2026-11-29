"""Lightning callback: log GPU memory per training step on global rank 0."""
import torch
from pytorch_lightning.callbacks import Callback

GiB = 1024**3


class MemLog(Callback):
    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        torch.cuda.reset_peak_memory_stats()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.is_global_zero:
            print(
                f"MEMLOG step={batch_idx} alloc={torch.cuda.memory_allocated() / GiB:.2f}GiB "
                f"peak={torch.cuda.max_memory_allocated() / GiB:.2f}GiB",
                flush=True,
            )
