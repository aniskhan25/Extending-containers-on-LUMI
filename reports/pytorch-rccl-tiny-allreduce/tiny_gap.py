"""Does a tiny all-reduce become slow again after a gap, as between training steps?

After a warm-up, each iteration does: large all-reduce, a gap of G ms, then a timed
all-reduce of TINY_N elements (default 1). GAPS_MS lists the gaps. The gap is
either idle (host sleep) or busy (matmuls on the GPU). Times per iteration are
reduced across ranks: min is close to the collective itself, max includes waiting
for the last rank. One process per GPU, launched by srun.
"""
import os
import statistics
import time

import torch
import torch.distributed as dist

ITERS = 20


def gap(ms: float, busy: bool, a: torch.Tensor) -> None:
    if ms == 0:
        return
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

    tiny = torch.zeros(int(os.environ.get("TINY_N", "1")), device="cuda")
    large = torch.zeros(4 << 20, device="cuda")
    a = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)
    for _ in range(10):
        dist.all_reduce(large)
        dist.all_reduce(tiny)
    torch.cuda.synchronize()

    for busy in (False, True):
        for ms in [int(m) for m in os.environ.get("GAPS_MS", "0,10,50,200").split(",")]:
            times = []
            for _ in range(ITERS):
                dist.all_reduce(large)
                torch.cuda.synchronize()
                gap(ms, busy, a)
                t0 = time.perf_counter()
                dist.all_reduce(tiny)
                torch.cuda.synchronize()
                times.append((time.perf_counter() - t0) * 1e6)
            t = torch.tensor(times, device="cuda")
            lo, hi = t.clone(), t.clone()
            dist.all_reduce(lo, op=dist.ReduceOp.MIN)
            dist.all_reduce(hi, op=dist.ReduceOp.MAX)
            if rank == 0:
                kind = "busy" if busy else "idle"
                print(
                    f"GAP cfg={cfg} ranks={world} n={tiny.numel()} gap={kind}:{ms}ms "
                    f"min_rank={statistics.median(lo.tolist()):.0f}us max_rank={statistics.median(hi.tolist()):.0f}us",
                    flush=True,
                )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
