"""Is a 1-element all-reduce slow because of the buffer, or because of when it runs?

All tensors hold 1 float32 element as far as RCCL can tell (pointer + count 1).
They are measured in this order, so the same tensor is timed before and after
the others, and buffers of different origin are compared. One process per GPU,
launched by srun.
"""
import os
import time

import torch
import torch.distributed as dist


def per_call_us(x: torch.Tensor, iters: int = 50) -> float:
    for _ in range(10):
        dist.all_reduce(x)
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()
    t0 = time.perf_counter()
    for _ in range(iters):
        dist.all_reduce(x)
        torch.cuda.synchronize()
    t = torch.tensor([(time.perf_counter() - t0) / iters * 1e6], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def main() -> None:
    rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
    local = int(os.environ["SLURM_LOCALID"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", local))
    cfg = os.environ["BENCH_CFG"]

    fresh = torch.zeros(1, device="cuda")
    steps = [
        ("fresh_first", lambda: fresh),
        ("slice_of_4KB", lambda: torch.zeros(1024, device="cuda")[:1]),
        ("fresh_again", lambda: fresh),
        ("fresh_new", lambda: torch.zeros(1, device="cuda")),
        ("slice_of_64B", lambda: torch.zeros(16, device="cuda")[:1]),
        ("slice_of_4MB", lambda: torch.zeros(1 << 20, device="cuda")[:1]),
        ("fresh_last", lambda: fresh),
    ]
    keep = []
    for name, make in steps:
        x = make()
        keep.append(x)
        us = per_call_us(x)
        if rank == 0:
            print(f"FOLLOW cfg={cfg} {name:14s} ptr={x.data_ptr():#x} us={us:.0f}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
