# Scaling measurement tools

These are the tools behind the scaling results recorded in the anemoi-demo
ROADMAP (2026-11-28 section).

## Step timing in anemoi-training

`steptime.py` and `phasetime.py` are Lightning callbacks. Put the directory on
`PYTHONPATH` inside the container and add the callback with a Hydra override:

```bash
export PYTHONPATH="/path/to/reports/scaling:${PYTHONPATH}"
anemoi-training train --config-name=training-multinode.yaml ... \
  'diagnostics.callbacks=[{_target_:steptime.StepTime}]'
```

- `StepTime` prints `STEPTIME epoch=E step=S dt=...` on global rank 0 for every
  training step after the first of each epoch. To get steady-state numbers,
  drop epoch 0 and take the median.
- `PhaseTime` prints the data wait, forward, backward (including the DDP
  gradient all-reduce), and optimizer times per step. It synchronizes the GPU at
  each boundary. For 4 steps of epoch 1 it also records a `torch.profiler`
  window and prints the top operators by device and CPU time.

- `StartupTime` prints wall-clock times for `fit_start`, `train_start` and the
  end of steps 0 and 4. Log `date +%s.%N` before `srun` to get the time from
  launch to the first step.
- `MemLog` prints allocated and peak GPU memory per step.

Settings for short, cheap runs:

```
dataloader.persistent_workers=True
diagnostics.enable_checkpointing=False
diagnostics.checkpoint.every_n_epochs.save_frequency=null
diagnostics.checkpoint.every_n_minutes.save_frequency=null
dataloader.limit_batches.validation=0
```

Set `TORCH_DISTRIBUTED_DEBUG` and `NCCL_DEBUG=INFO` only for debugging. DETAIL
mode more than doubles the step time at 32 nodes.

## Communication benchmark

`allreduce_bench.py` reproduces the shape of anemoi's DDP gradient sync without
any training: 47 M float32 values, in 25, 100 and 200 MB buckets and as a single
tensor, plus the latency of a 1-element all-reduce. Launch one process per GPU
with srun, with `MASTER_ADDR`, `MASTER_PORT` and `BENCH_CFG` set. RCCL reads
`NCCL_*` variables when the communicator is created, so compare settings as
separate srun steps inside one allocation. That keeps the startup and queue
cost low.

## Costs to keep in mind

- At 64 nodes and batch 1, an epoch of the demo dataset is about 3 steps. In
  one 13-minute, 64-node run only 15 s were timed steps; the rest was startup and
  the overhead between epochs. Use as few epochs as possible, and no validation.
- The overhead grows roughly linearly with the node count. Tune at 16 to 32
  nodes, and confirm only the final setting at 64 or more.

## Startup at scale

At 128 to 256 nodes, startup cost more than the timed steps. These rules are
built into the anemoi-demo full-node launchers:

- no Lustre directories on `PYTHONPATH`;
- configs and `HOME` copied to node-local `/tmp`;
- only rank 0 writes a log;
- a slim Triton cache, built once on one node for the config and unpacked per node
  (`ANEMOI_TRITON_CACHE_TAR`).

Copying a multi-GB `~/.triton` to every node took 13 minutes at 128 nodes. A
70 MB per-config tar unpacks in seconds. With these rules, the first step came
after 146 s at 128 nodes (about 600 s before) and about 280 s at 256 nodes.
