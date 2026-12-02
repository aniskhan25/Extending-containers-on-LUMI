"""What gets a 1-element all-reduce out of the slow state, and does it stay out?

Measures the median time of a 1-element all-reduce (synchronized after each call):
  first          before any other all-reduce
  after_16       after 10 all-reduces of 16 elements
  after_large    after 10 all-reduces of 4M elements
  interleaved    each tiny call right after a 4M-element all-reduce, as in training
                 (gradients, then loss)
One process per GPU, launched by srun.
"""
import os
import statistics
import time

import torch
import torch.distributed as dist


def tiny_median_us(x: torch.Tensor, before=None, iters: int = 50) -> float:
    times = []
    for _ in range(iters):
        if before is not None:
            dist.all_reduce(before)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dist.all_reduce(x)
        torch.cuda.synchronize()
        times.append(time.perf_counter() - t0)
    t = torch.tensor([statistics.median(times) * 1e6], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def run(tensor: torch.Tensor, times: int) -> None:
    for _ in range(times):
        dist.all_reduce(tensor)
    torch.cuda.synchronize()


def main() -> None:
    rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
    local = int(os.environ["SLURM_LOCALID"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", local))
    cfg = os.environ["BENCH_CFG"]

    tiny = torch.zeros(1, device="cuda")
    n16 = torch.zeros(16, device="cuda")
    large = torch.zeros(4 << 20, device="cuda")
    results = {"first": tiny_median_us(tiny)}
    run(n16, 10)
    results["after_16"] = tiny_median_us(tiny)
    run(large, 10)
    results["after_large"] = tiny_median_us(tiny)
    results["interleaved"] = tiny_median_us(tiny, before=large)
    if rank == 0:
        print(f"FIX cfg={cfg} ranks={world} " + " ".join(f"{k}={v:.0f}us" for k, v in results.items()), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
