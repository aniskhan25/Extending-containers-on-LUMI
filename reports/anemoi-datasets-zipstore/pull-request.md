Title: fix: reopen zip stores in processes forked after they were opened

## Description
Makes the compat `ZipStore` (zarr 2 and zarr 3) safe to read from processes forked after the store was opened, such as PyTorch DataLoader workers.

## What problem does this change solve?
Bugfix. A `ZipStore` holds one `zipfile.ZipFile`, which seeks and reads on one file descriptor. Forked processes share that descriptor's offset with their parent and siblings, so concurrent reads interleave and fail with `zipfile.BadZipFile` (`Overlapped entries`, `Bad magic number for file header`, or a file name that differs from the directory). It can also silently return wrong bytes.

Each compat `ZipStore` now records the process that opened the archive. A read-only store reopens the archive the first time another process uses it. Write modes are unchanged. The hook is the attribute that holds the archive: `zf` in zarr 2 and `_zf` in zarr 3. That makes it work with zarr 3.4.1, which reads `self._zf` directly, as well as 3.4.2, which goes through `_zipfile()`. Pickling still works (the `spawn`/`forkserver` path).

## What issue or task does this change relate to?
Fixes #<issue>

## Additional notes
- New test `tests/test_zip_store.py`: forks 4 readers after the parent has read from a zip store, and checks every row they read.
  - Without this change it fails on zarr 2.18.7, 3.4.1 and 3.4.2.
  - With it, it passes on all three.
- `tests/test_compat.py` and `tests/test_open_zarr.py` pass on zarr 2.18.7 and 3.4.2.
- Tested in a parallel setting: anemoi-training 0.17.2, 1 GPU with 4 workers each for training and validation, 15 epochs on a zip dataset. It crashes without this change and completes with it. Before the fix the same crash also appeared at 8 nodes x 8 GPUs.
