Title: Zip datasets fail with BadZipFile in forked DataLoader workers

**Describe the bug**

Training on a `.zip` dataset with `num_workers > 0` crashes at random in a worker:

```
zipfile.BadZipFile: Overlapped entries: 'data/1381.0.0.0' (possible zip bomb)
zipfile.BadZipFile: Bad magic number for file header
```

The compat `ZipStore` (zarr 2 and 3) holds one `zipfile.ZipFile`, which seeks and reads on one file descriptor. Workers forked after the dataset was opened share that descriptor's offset, so their reads interleave. `spawn` and `forkserver` are not affected.

It shows up more since anemoi-training 0.17.2, where `persistent_workers` defaults to false (ecmwf/anemoi-core#1433), so workers are forked every epoch.

**Version number**

anemoi-datasets 0.5.51, zarr 2.18.7, Python 3.12. Also fails on main (8bc6d194) with zarr 2.18.7 and 3.4.2.

**To Reproduce**

Open a zip dataset, read once, then fork 4 processes doing 200 random reads each. 550 of 800 reads fail. If each child opens the dataset itself, none fail.

```python
import multiprocessing as mp
import numpy as np
from anemoi.datasets import open_dataset

def reader(ds, seed, q):
    rng, errors = np.random.default_rng(seed), 0
    for _ in range(200):
        try:
            ds[int(rng.integers(0, len(ds)))]
        except Exception:
            errors += 1
    q.put(errors)

if __name__ == "__main__":
    ds = open_dataset("era5-o48-2020-2021-6h-v1.zip")
    ds[0]
    ctx = mp.get_context("fork")
    q = ctx.Queue()
    procs = [ctx.Process(target=reader, args=(ds, s, q)) for s in range(4)]
    for p in procs: p.start()
    print(sum(q.get() for _ in procs), "failed reads of 800")
```

**Expected behavior**

Reads in forked workers return the right data.

**Workaround**

Unzip the dataset to `.zarr`, or set `dataloader.multiprocessing_context: forkserver`.
