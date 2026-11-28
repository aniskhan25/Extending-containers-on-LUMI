"""Reproduce BadZipFile from a zip-backed anemoi dataset shared across fork().

Usage: python zipfork_repro.py /path/to/dataset.zip

Opens the dataset and reads once in the parent (as a training process does), then
forks 4 readers doing 200 random reads each. Prints the number of failed reads when
the children inherit the open dataset, and when each child opens it itself.
"""

import multiprocessing as mp
import sys

import numpy as np
from anemoi.datasets import open_dataset

N_PROC, N_READS = 4, 200


def reader(path, ds, seed, reopen, queue):
    if reopen:
        ds = open_dataset(path)
    rng = np.random.default_rng(seed)
    errors, first = 0, None
    for _ in range(N_READS):
        try:
            ds[int(rng.integers(0, len(ds)))]
        except Exception as e:  # noqa: BLE001
            errors += 1
            first = first or f"{type(e).__name__}: {e}"
    queue.put((errors, first))


def run(path, reopen):
    ds = open_dataset(path)
    ds[0]
    ctx = mp.get_context("fork")
    queue = ctx.Queue()
    procs = [ctx.Process(target=reader, args=(path, ds, s, reopen, queue)) for s in range(N_PROC)]
    for p in procs:
        p.start()
    results = [queue.get() for _ in procs]
    for p in procs:
        p.join()
    errors = sum(r[0] for r in results)
    first = next((r[1] for r in results if r[1]), None)
    print(f"reopen_in_child={reopen}: {errors} failed reads of {N_PROC * N_READS}; first error: {first}")


if __name__ == "__main__":
    run(sys.argv[1], reopen=False)
    run(sys.argv[1], reopen=True)
