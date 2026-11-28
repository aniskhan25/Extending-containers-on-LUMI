"""Tiny all-reduce latency: waiting after every call versus 50 calls back to back."""
import os
import time

import torch
import torch.distributed as dist


def timed(fn, iters: int) -> float:
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    fn(iters)
    torch.cuda.synchronize()
    t = torch.tensor([(time.perf_counter() - t0) / iters], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def main() -> None:
    rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
    local = int(os.environ["SLURM_LOCALID"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", local))
    cfg = os.environ["BENCH_CFG"]
    for n in (1, 16):
        x = torch.zeros(n, device="cuda")

        def each(iters):
            for _ in range(iters):
                dist.all_reduce(x)
                torch.cuda.synchronize()

        def pipelined(iters):
            for _ in range(iters):
                dist.all_reduce(x)

        def item(iters):
            for _ in range(iters):
                dist.all_reduce(x)
                x[0].item()

        timed(pipelined, 10)
        for mode, fn in (("sync_each", each), ("back_to_back", pipelined), ("item_each", item)):
            us = timed(fn, 50) * 1e6
            if rank == 0:
                print(f"\nTINY cfg={cfg} ranks={world} elements={n} mode={mode} us_per_call={us:.1f}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
