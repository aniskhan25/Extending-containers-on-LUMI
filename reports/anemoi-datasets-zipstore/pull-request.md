Title: fix: reopen zip stores in processes forked after they were opened

## Description
A process forked after a `ZipStore` was opened, such as a DataLoader worker, shares the parent's file offset, so concurrent reads fail with `zipfile.BadZipFile`. The compat `ZipStore` for zarr 2 and 3 now records which process opened the archive and, in read mode, reopens it the first time another process uses it. Write mode and pickling are unchanged.

## What issue or task does this change relate to?
Fixes #860

## Additional notes
- New `tests/test_zip_store.py` forks 4 readers after the parent has read, and checks every row. It fails on main (8bc6d194) with zarr 2.18.7 and 3.4.2, and passes with this change.
- `test_compat.py` and `test_open_zarr.py` still pass.
- A 15-epoch anemoi-training run on a zip dataset with 4 workers crashes without this change and completes with it.
