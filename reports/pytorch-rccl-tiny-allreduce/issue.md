Title: MI250X: the first RCCL all-reduce after a pause of 5-10 ms is 8-15x slower

To: LUMI support, for AMD (and HPE if it is a platform setting).

## Summary

On LUMI-G, a small all-reduce that follows a pause of about 5-10 ms takes much longer than the same call back to back. It happens on a single node, so the network is not involved. The time is spent inside the collective kernel on the GPU. Only the first collective after the pause is slow; a second one right after it runs at full speed.

1-element float32 all-reduce, median time of the fastest rank:

| Pause before the call | 0 | 1 ms | 2 ms | 5 ms | 10 ms | 20 ms |
|---|---|---|---|---|---|---|
| 1 node (8 GCDs), GPU idle | 0.09 ms | 0.09 | 0.11 | 0.14 | 0.62 | 0.66 |
| 1 node (8 GCDs), GPU busy with matmuls | 0.08 ms | 0.10 | 0.10 | 0.63 | 0.62 | 0.29 |
| 8 nodes (64 GCDs), 50 ms pause | 0.22 ms | | | | | 3.4-3.5 |

The sharp step between 2 and 10 ms looks like a power-management timer, for example on the xGMI or PCIe links. Is there such a setting, and can it be changed on LUMI, in the driver, or in RCCL?

## What we checked (1 node, 50 ms pause)

| | idle pause | busy pause |
|---|---|---|
| all-reduce, host-timed (0.08 ms without a pause) | 1.06 ms | 0.97 ms |
| all-reduce, timed with GPU events | 1.02 ms | 0.81 ms |
| a 1-element add kernel, no communication (0.03 ms without a pause) | 0.10 ms | 0.03 ms |
| an add kernel first, then the all-reduce | 1.05 ms | 0.82 ms |
| an untimed all-reduce first, then the timed one | 0.10 ms | 0.09 ms |

At 64 GCDs, none of these removed the slowdown: `NCCL_ALGO=Tree` and `NCCL_PROTO=Simple` (both slower), 16 elements instead of 1 (about half the time), and busy-looping processes on each rank's CPU cores. The official PyTorch 2.11.0+rocm7.2 wheel, with its own RCCL build, behaves the same as the LAIF build.

## A second, smaller effect

Before the first all-reduce of 16 or more elements on a communicator, all-reduces of fewer than 16 float32 take about 12 ms at 64 GCDs (0.25 ms afterwards). RCCL picks Ring/LL for 4 bytes and Tree/LL for 64 bytes. One larger all-reduce removes it for good. `NCCL_RUNTIME_CONNECT=0` does not.

## Why it matters

Training loops do a short collective (a loss or metric sync) after each forward pass, which is always longer than 10 ms. In anemoi-training at 64 nodes, removing one such per-step sync raised scaling efficiency from 61% to 80%.

## Reproducer

`tiny_gap.py` (one process per GCD, launched by srun) and `run-gap.sh`:

```
RUNS="threshold|1|GAPS_MS=0,1,2,5,10,20" sbatch --export=ALL,RUNS --account=<project> --nodes=1 run-gap.sh
```

`tiny_wake.py` gives the table above. `tiny_fix.py` shows the second effect.

## Environment

- LUMI-G: AMD MI250X (8 GCDs per node), HPE Slingshot-11
- LAIF container `lumi-multitorch-full-u24r72f21m50t211-20261028_090706`: ROCm 7.2.4, PyTorch 2.11.0+rocm7.2 (LAIF build), RCCL 2.27.7, aws-ofi-nccl 1.21.1, libfabric 2.1 (cxi)
- One process per GCD, `init_process_group("nccl", device_id=...)`
