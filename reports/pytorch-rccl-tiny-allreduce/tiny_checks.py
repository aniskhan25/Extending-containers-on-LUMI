"""Tiny all-reduce latency for one PyTorch setup, one process per GPU, launched by srun.

LAZY=1 skips device_id in init_process_group (lazy communicator init).
BENCH_CFG names the run in the output.
"""
import os
import time

import torch
import torch.distributed as dist


def loaded_rccl() -> str:
    with open("/proc/self/maps") as maps:
        paths = {line.split()[-1] for line in maps if "librccl" in line or "libnccl" in line}
    return ",".join(sorted(paths)) or "none"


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
    kwargs = {} if os.environ.get("LAZY") == "1" else {"device_id": torch.device("cuda", local)}
    dist.init_process_group("nccl", rank=rank, world_size=world, **kwargs)
    cfg = os.environ["BENCH_CFG"]

    big = torch.zeros(1024, device="cuda")
    tensors = {
        "n1": torch.zeros(1, device="cuda"),
        "n8": torch.zeros(8, device="cuda"),
        "n16": torch.zeros(16, device="cuda"),
        "slice1": big[:1],
        "offset1": big[17:18],
    }
    results = {name: per_call_us(x) for name, x in tensors.items()}
    if rank == 0:
        print(f"CHECK cfg={cfg} ranks={world} torch={torch.__version__} rccl={torch.cuda.nccl.version()}", flush=True)
        print(f"CHECK cfg={cfg} lib={loaded_rccl()}", flush=True)
        print(f"CHECK cfg={cfg} " + " ".join(f"{k}={v:.0f}us" for k, v in results.items()), flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
