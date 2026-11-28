"""All-reduce benchmark shaped like anemoi's DDP gradient sync (47 M fp32 parameters)."""
import os
import statistics
import time

import torch
import torch.distributed as dist

N_PARAMS = 47_000_000
BUCKETS_MB = [25, 100, 200, 0]  # 0 = one all-reduce over all gradients


def median_max(times: list[float]) -> float:
    """Median over iterations on this rank, then the maximum over ranks."""
    t = torch.tensor([statistics.median(times)], device="cuda")
    dist.all_reduce(t, op=dist.ReduceOp.MAX)
    return t.item()


def main() -> None:
    rank, world = int(os.environ["SLURM_PROCID"]), int(os.environ["SLURM_NTASKS"])
    local = int(os.environ["SLURM_LOCALID"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", rank=rank, world_size=world, device_id=torch.device("cuda", local))
    cfg, nodes = os.environ["BENCH_CFG"], world // 8

    small = torch.zeros(1, device="cuda")
    times = []
    for i in range(120):
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        dist.all_reduce(small)
        torch.cuda.synchronize()
        if i >= 20:
            times.append(time.perf_counter() - t0)
    lat = median_max(times)
    if rank == 0:
        print(f"BENCH cfg={cfg} nodes={nodes} ranks={world} latency_us={lat * 1e6:.1f}", flush=True)

    grads = torch.zeros(N_PARAMS, device="cuda")
    for mb in BUCKETS_MB:
        chunks = list(grads.split(int(mb * 2**20) // 4)) if mb else [grads]
        times = []
        for i in range(25):
            torch.cuda.synchronize()
            dist.barrier()
            t0 = time.perf_counter()
            works = [dist.all_reduce(c, async_op=True) for c in chunks]
            for w in works:
                w.wait()
            torch.cuda.synchronize()
            if i >= 5:
                times.append(time.perf_counter() - t0)
        step = median_max(times)
        busbw = N_PARAMS * 4 / step * 2 * (world - 1) / world / 1e9
        if rank == 0:
            print(
                f"BENCH cfg={cfg} nodes={nodes} ranks={world} bucket_mb={mb or 'all'} "
                f"allreduces={len(chunks)} step_ms={step * 1e3:.1f} busbw_GBs={busbw:.1f}",
                flush=True,
            )
    dist.destroy_process_group()


if __name__ == "__main__":
    main()
