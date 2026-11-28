"""Lightning callback: per-phase step timing and a short torch.profiler window, on global rank 0."""
import time

import torch
from pytorch_lightning.callbacks import Callback


def _now() -> float:
    torch.cuda.synchronize()
    return time.perf_counter()


class PhaseTime(Callback):
    def __init__(self, profile_epoch: int = 1, profile_first: int = 1, profile_steps: int = 4) -> None:
        self.profile_epoch = profile_epoch
        self.profile_first = profile_first
        self.profile_steps = profile_steps
        self._prof = None

    def on_train_epoch_start(self, trainer, pl_module):
        self._end = None

    def on_train_batch_start(self, trainer, pl_module, batch, batch_idx):
        if (
            trainer.is_global_zero
            and trainer.current_epoch == self.profile_epoch
            and batch_idx == self.profile_first
        ):
            try:
                self._prof = torch.profiler.profile(
                    activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA]
                )
                self._prof.__enter__()
            except Exception as e:  # noqa: BLE001
                print(f"PROFILER failed to start: {e!r}", flush=True)
                self._prof = None
        t = _now()
        self._data = None if self._end is None else t - self._end
        self._start = t

    def on_before_backward(self, trainer, pl_module, loss):
        self._fwd = _now()

    def on_after_backward(self, trainer, pl_module):
        self._bwd = _now()

    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
        self._opt = _now()

    def on_train_batch_end(self, trainer, pl_module, outputs, batch, batch_idx):
        t = _now()
        if trainer.is_global_zero and self._data is not None:
            print(
                f"PHASE epoch={trainer.current_epoch} step={batch_idx} data={self._data:.4f} "
                f"fwd={self._fwd - self._start:.4f} bwd={self._bwd - self._fwd:.4f} "
                f"gap={self._opt - self._bwd:.4f} opt={t - self._opt:.4f} total={t - self._start + self._data:.4f}",
                flush=True,
            )
        if self._prof is not None and batch_idx == self.profile_first + self.profile_steps - 1:
            self._prof.__exit__(None, None, None)
            ka = self._prof.key_averages()
            print(f"PROFILE over {self.profile_steps} steps, sorted by device time", flush=True)
            print(ka.table(sort_by="device_time_total", row_limit=30, max_name_column_width=70), flush=True)
            print("PROFILE sorted by CPU time", flush=True)
            print(ka.table(sort_by="cpu_time_total", row_limit=30, max_name_column_width=70), flush=True)
            self._prof = None
        self._end = _now()
