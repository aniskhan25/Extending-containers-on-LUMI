"""Lightning callback: print wall-clock times of startup milestones on global rank 0."""
import time

from pytorch_lightning.callbacks import Callback


class StartupTime(Callback):
    def _print(self, trainer, what):
        if trainer.is_global_zero:
            print(f"STARTUP {what} t={time.time():.1f}", flush=True)

    def on_fit_start(self, trainer, pl_module):
        self._print(trainer, "fit_start")

    def on_train_start(self, trainer, pl_module):
        self._print(trainer, "train_start")

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        if trainer.current_epoch == 0 and batch_idx in (0, 4):
            self._print(trainer, f"step{batch_idx}_done")
