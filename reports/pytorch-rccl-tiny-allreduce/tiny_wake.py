"""After a gap, is every GPU operation slow, or only the all-reduce? Does a
preceding operation help?

After a warm-up, each iteration does: large all-reduce, a gap of GAP_MS (busy
matmuls on the GPU, or idle), an optional preceding step, then a timed operation.
Cases:
  ar               1-element all-reduce
  ar_events        same, timed on the GPU with events
  kernel           1-element add, no communication
  kernel_then_ar   1-element add and synchronize, then the timed all-reduce
  ar_then_ar       an untimed 1-element all-reduce, then the timed one
Times are reduced across ranks (min and max of the per-iteration time; medians
over iterations). One process per GPU, launched by srun.
"""
import os
import statistics
import time

import torch
import torch.distributed as dist

ITERS = 20


def gap(ms: float, busy: bool, a: torch.Tensor) -> None:
    end = time.perf_counter() + ms / 1000
    if not busy:
        time.sleep(ms / 1000)
        return
    while time.perf_counter() < end:
        a @ a
        torch.cuda.synchronize()


def main() -> None:
    rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
    local = int(os.environ["SLURM_LOCALID"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", local))
    cfg = os.environ["BENCH_CFG"]
    gap_ms = float(os.environ.get("GAP_MS", "50"))

    tiny = torch.zeros(1, device="cuda")
    other = torch.zeros(1, device="cuda")
    large = torch.zeros(4 << 20, device="cuda")
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(10):
        dist.all_reduce(large)
        dist.all_reduce(tiny)
        other.add_(1)
    torch.cuda.synchronize()

    def ar():
        dist.all_reduce(tiny)

    def kernel():
        other.add_(1)

    def kernel_then_ar():
        dist.all_reduce(tiny)

    def ar_then_ar():
        dist.all_reduce(tiny)

    before = {"kernel_then_ar": kernel, "ar_then_ar": lambda: dist.all_reduce(other)}
    cases = {"ar": ar, "ar_events": ar, "kernel": kernel, "kernel_then_ar": kernel_then_ar, "ar_then_ar": ar_then_ar}

    for busy in (False, True):
        for ms in (0, gap_ms):
            for name, op in cases.items():
                times = []
                for _ in range(ITERS):
                    dist.all_reduce(large)
                    torch.cuda.synchronize()
                    if ms:
                        gap(ms, busy, a)
                    if name in before:
                        before[name]()
                        torch.cuda.synchronize()
                    if name == "ar_events":
                        start.record()
                        op()
                        end.record()
                        torch.cuda.synchronize()
                        times.append(start.elapsed_time(end) * 1000)
                    else:
                        t0 = time.perf_counter()
                        op()
                        torch.cuda.synchronize()
                        times.append((time.perf_counter() - t0) * 1e6)
                t = torch.tensor(times, device="cuda")
                lo, hi = t.clone(), t.clone()
                dist.all_reduce(lo, op=dist.ReduceOp.MIN)
                dist.all_reduce(hi, op=dist.ReduceOp.MAX)
                if rank == 0:
                    kind = "busy" if busy else "idle"
                    print(
                        f"WAKE cfg={cfg} ranks={world} gap={kind}:{ms:g}ms {name:15s} "
                        f"min_rank={statistics.median(lo.tolist()):.0f}us "
                        f"max_rank={statistics.median(hi.tolist()):.0f}us",
                        flush=True,
                    )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
