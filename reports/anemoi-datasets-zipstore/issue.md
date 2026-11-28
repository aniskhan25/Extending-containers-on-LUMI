Title: Zip datasets fail with BadZipFile in forked DataLoader workers

## What happens

Training on a zip-packed dataset (`*.zip`) with `dataloader.num_workers > 0` crashes at random in a worker with one of:

```
zipfile.BadZipFile: Overlapped entries: 'data/1381.0.0.0' (possible zip bomb)
zipfile.BadZipFile: Bad magic number for file header
zipfile.BadZipFile: File name in directory 'data/1383.0.0.0' and header b'data/2372.0.0.0' differ.
```

The traceback ends in `anemoi.datasets.usage.gridded.store` -> zarr `ZipStore.__getitem__` -> `zipfile.ZipFile.open`.

## Cause

`name_to_zarr_store()` opens a `ZipStore` once, in the process that calls `open_dataset()`. Both zarr 2 and zarr 3 `ZipStore` hold one `zipfile.ZipFile`, which reads by seeking and then reading on one file descriptor. DataLoader workers started with `fork` (the default on Linux) inherit the open store. Parent and workers then share the descriptor's file offset, so their reads interleave and return bytes from the wrong place. The `threading` lock in `ZipStore` does not help across processes. With `spawn`/`forkserver`, the store is pickled and reopened, so it works.

## Reproduction

The script below, with no anemoi-training needed, opens a dataset, reads once, and forks 4 readers doing 200 random reads each. Real ERA5 o48 zip (2.5 GB), Python 3.12.3:

| | failed reads |
|---|---|
| zarr 2.18.7, store inherited across fork | 550 / 800 |
| zarr 3.4.2, store inherited across fork | 555 / 800 |
| each child calls `open_dataset()` itself | 0 / 800 |

<details><summary>script</summary>

```python
import multiprocessing as mp
import numpy as np
from anemoi.datasets import open_dataset

PATH = "era5-o48-2020-2021-6h-v1.zip"

def reader(ds, seed, q):
    rng, errors = np.random.default_rng(seed), 0
    for _ in range(200):
        try:
            ds[int(rng.integers(0, len(ds)))]
        except Exception:
            errors += 1
    q.put(errors)

if __name__ == "__main__":
    ds = open_dataset(PATH)
    ds[0]
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    procs = [ctx.Process(target=reader, args=(ds, s, q)) for s in range(4)]
    for p in procs: p.start()
    print(sum(q.get() for _ in procs), "failed reads of 800")
    for p in procs: p.join()
```
</details>

In anemoi-training, on 1 GPU (AMD MI250X, LUMI) with `num_workers: 4` for training and validation:

| | result |
|---|---|
| anemoi-training 0.16.0 | `Overlapped entries` before the first epoch |
| anemoi-training 0.17.2 | `Bad magic number for file header` in the sanity check |
| anemoi-training 0.17.2 + the fix below | 15 epochs completed |

## Why it shows up now

The bug is old. With anemoi-training's defaults up to 0.17.1 (persistent workers, often `num_workers: 1`), workers rarely read at the same time, so it stayed hidden. anemoi-training 0.17.2 (ecmwf/anemoi-core#1433) made `persistent_workers` default to false, so workers are forked again every epoch. Since then we see the crash at epoch boundaries in multi-node runs with 1 worker per GPU (1 failing rank out of 64 at 8 nodes).

## Workarounds

- Unzip the dataset into a `.zarr` directory.
- `dataloader.multiprocessing_context: forkserver` (or `spawn`) should also avoid it, because the store is then pickled and reopened in each worker. I checked that a zip store reads correctly under `spawn`, but did not try this setting in a full training run.
