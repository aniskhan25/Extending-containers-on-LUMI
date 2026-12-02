Title: Training loss is all-reduced across ranks on every step

`training_step` in `anemoi/training/train/methods/base.py` logs the loss with `on_step=True, on_epoch=True, sync_dist=True`. Lightning then all-reduces it across all ranks on every step. This blocking single-value collective gets slower as the rank count grows. Still the case on main (9ed1bf0).

## Impact

anemoi-training 0.18.1, per-GPU batch 1, LUMI-G (AMD MI250X), median step time:

| Nodes (GPUs) | with per-step sync | without |
|---|---|---|
| 32 (256) | 0.577 s | 0.492 s |
| 64 (512) | 0.710 s | 0.541 s |

At 64 nodes that is 31% more throughput (scaling efficiency 61% -> 80%).

## Proposed change

Log the step value per rank without syncing, and keep the epoch value synced. The metric names stay the same (`train_<loss>_loss_step`, `train_<loss>_loss_epoch`).

```python
name = "train_" + self._get_loss_name() + "_loss"
self.log(name + "_step", train_loss, on_epoch=False, on_step=True, prog_bar=True,
         logger=self.logger_enabled, batch_size=batch.batch_size, sync_dist=False)
self.log(name + "_epoch", train_loss, on_epoch=True, on_step=False, prog_bar=True,
         logger=self.logger_enabled, batch_size=batch.batch_size, sync_dist=True)
```

Trade-off: the per-step value shown is rank 0's loss, not the global mean. A config option could keep the old behaviour.
