"""All-reduce latency versus message size (median over iterations, max over ranks)."""
import os
import statistics
import time

import torch
import torch.distributed as dist

SIZES = [1, 2, 4, 8, 16, 32, 64, 128, 256, 1024]  # float32 elements


def main() -> None:
    rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
    local = int(os.environ["SLURM_LOCALID"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", local))
    cfg = os.environ["BENCH_CFG"]
    for n in SIZES:
        x = torch.zeros(n, device="cuda")
        times = []
        for i in range(60):
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            dist.all_reduce(x)
            torch.cuda.synchronize()
            if i >= 10:
                times.append(time.perf_counter() - t0)
        t = torch.tensor([statistics.median(times)], device="cuda")
        dist.all_reduce(t, op=dist.ReduceOp.MAX)
        if rank == 0:
            print(f"\nLAT cfg={cfg} ranks={world} bytes={4 * n} us={t.item() * 1e6:.1f}", flush=True)
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
