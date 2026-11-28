"""Lightning callback: print the wall time of every training step on global rank 0."""
import time

from pytorch_lightning.callbacks import Callback


class StepTime(Callback):
    def on_train_epoch_start(self, trainer, pl_module):
        self._last = None

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        now = time.perf_counter()
        if trainer.is_global_zero and self._last is not None:
            print(f"STEPTIME epoch={trainer.current_epoch} step={batch_idx} dt={now - self._last:.4f}", flush=True)
        self._last = now
