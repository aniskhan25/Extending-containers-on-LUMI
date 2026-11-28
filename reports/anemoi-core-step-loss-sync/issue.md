Title: Training loss is all-reduced across ranks on every step (sync_dist=True, on_step=True)

Target: ecmwf/anemoi-core (anemoi-training). The fix as a patch against 0.18.1 is
`patches/anemoi-training-step-loss-no-sync.patch` in this repository.

## What happens

`training_step` in `anemoi/training/train/methods/base.py` logs the training loss
with `on_step=True, on_epoch=True, sync_dist=True`. Lightning then all-reduces the
scalar loss across all ranks on every step, and the step value goes to the progress
bar, so every step waits for that collective.

An all-reduce of one value is a latency-bound collective whose cost grows with the
number of ranks. On LUMI-G (AMD MI250X, PyTorch 2.11 + ROCm 7.2) it is
particularly slow (about 12 ms at 64 ranks, 23 ms at 128; see
`../pytorch-rccl-tiny-allreduce/`), but it adds a blocking collective per step on
any system.

## Measured impact

anemoi-training 0.18.1, ERA5 o48, `training-multinode`, per-GPU batch 1,
median step time on rank 0 (1 node: 0.432 s):

| Nodes (GPUs) | with per-step sync | without | efficiency with -> without |
|---|---|---|---|
| 32 (256) | 0.577 s | 0.492 s | 75% -> 88% |
| 64 (512) | 0.710 s | 0.541 s | 61% -> 80% |

At 64 nodes that is 31% more throughput. Collective logging on 2 nodes confirms
the change removes 2 single-value all-reduces per step and nothing else.

## Proposed change

Log the step value of each rank without syncing, and keep the epoch value synced
(Lightning then all-reduces once per epoch). The metric names stay those Lightning
already produces for an on_step and on_epoch metric, `train_<loss>_loss_step` and
`train_<loss>_loss_epoch`, so callbacks such as early stopping on
`train_<loss>_epoch` are unaffected:

```python
name = "train_" + self._get_loss_name() + "_loss"
self.log(name + "_step", train_loss, on_epoch=False, on_step=True, prog_bar=True,
         logger=self.logger_enabled, batch_size=batch.batch_size, sync_dist=False)
self.log(name + "_epoch", train_loss, on_epoch=True, on_step=False, prog_bar=True,
         logger=self.logger_enabled, batch_size=batch.batch_size, sync_dist=True)
```

Trade-off: the per-step value in the progress bar and logger is rank 0's loss,
not the global mean. An option (for example `diagnostics.log.sync_step_loss`)
could keep the old behaviour for users who want it.
