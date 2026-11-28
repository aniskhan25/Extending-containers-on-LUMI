Title: [ROCm] all_reduce of fewer than 16 float32 values takes ~12 ms at 64 ranks through ProcessGroupNCCL; rccl-tests with the same RCCL takes 0.19 ms

Targets: pytorch/pytorch (module: rocm), with a copy to LUMI / LAIF support.

## Summary

On LUMI-G, a `torch.distributed.all_reduce` of a tensor with fewer than 16
float32 elements takes about 12 ms at 64 ranks (8 nodes) and 23 ms at 128 ranks,
growing with the rank count. From 16 elements up it takes about 0.1 ms. rccl-tests
`all_reduce_perf`, loading the same `librccl.so`, does a 4-byte all-reduce in
0.19 ms at 64 ranks.

The slow case is common in training: Lightning's `self.log(..., sync_dist=True)`
all-reduces a scalar. In anemoi-training this cost about 0.085 s per step at 32
nodes, and removing that one per-step sync raised 64-node efficiency from 61% to 80%.

## Environment

- LUMI-G: AMD MI250X (8 GCDs per node), HPE Slingshot-11 (4 CXI NICs per node)
- LAIF container `lumi-multitorch-full-u24r72f21m50t211-20261028_090706`:
  Ubuntu 24.04, ROCm 7.2.4, PyTorch `2.11.0+rocm7.2` (LAIF build),
  RCCL 2.27.7 (`/opt/rocm-7.2.4/lib/librccl.so.1`, loaded by both PyTorch and
  rccl-tests), aws-ofi-nccl 1.21.1, libfabric 2.1 (cxi)
- Container environment: `NCCL_NET_PLUGIN=librccl-net.so`, `RCCL_MSCCL_ENABLE=0`,
  `TORCH_NCCL_HIGH_PRIORITY=1`, `FI_MR_CACHE_MONITOR=kdreg2`
- One process per GCD, `srun --cpu-bind=mask_cpu` (6 cores per rank),
  `init_process_group("nccl", device_id=...)`

## Measurements

PyTorch, median latency per call (us), 64 ranks:

| elements | 1 | 2 | 4 | 8 | 16 | 32 | 64 | 128 | 256 | 1024 |
|---|---|---|---|---|---|---|---|---|---|---|
| us | 12018 | 12034 | 12015 | 11037 | 116 | 110 | 111 | 115 | 120 | 130 |

1 element versus rank count: 0.13 ms at 16 ranks, 11.8 ms at 64, 22.9 ms at 128.

Same 64 ranks, by mode:

| | 1 element | 16 elements |
|---|---|---|
| rccl-tests, blocking (`-z 1`) | 0.24 ms | 0.10 ms |
| rccl-tests, non-blocking (`-z 0`) | 0.19 ms | 0.06 ms |
| PyTorch, `torch.cuda.synchronize()` after each call | 11.9 ms | 0.12 ms |
| PyTorch, 50 calls back to back, one synchronize | 11.8 ms | 0.08 ms |
| PyTorch, `.item()` after each call | 11.9 ms | 0.13 ms |
| PyTorch with `TORCH_NCCL_HIGH_PRIORITY=0` | same | same |

So the time is spent in the collective itself as PyTorch issues it, not in the
host wait.

None of these changed the 1-element time (each tested separately):
`NCCL_PROTO=Simple|LL|LL128`, `NCCL_ALGO=Ring|Tree`, `NCCL_MAX_NCHANNELS=4|8`,
`NCCL_NET_GDR_LEVEL=PHB` (GDR confirmed on), `NCCL_IGNORE_CPU_AFFINITY=1`,
`--cpu-bind=none`, `HSA_ENABLE_INTERRUPT=0`, `HSA_NO_SCRATCH_RECLAIM=1`,
`FI_CXI_FC_RETRY_USEC_DELAY=0`, `FI_CXI_RX_MATCH_MODE=software|hybrid`,
the OLCF Frontier `FI_CXI_*` set, and the CSCS `FI_CXI_RDZV_*` zero settings.
(`OFI_NCCL_PROTOCOL=RDMA` aborts.)

Not yet tested: lazy communicator init (no `device_id`), non-blocking
communicators, and other communicator config fields PyTorch sets that
rccl-tests does not.

## Reproducer

`tiny_modes.py` and `latency_counts.py` (one process per GPU, launched by srun),
`run-tiny-modes.sh` (Slurm job: rccl-tests and PyTorch side by side).
