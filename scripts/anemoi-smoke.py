#!/usr/bin/env python
"""Smoke test for the LUMI Anemoi container."""

from __future__ import annotations

import importlib

import torch


def check_import(name: str) -> str:
    try:
        module = importlib.import_module(name)
    except Exception as exc:  # noqa: BLE001
        return f"FAIL  {name}: {exc.__class__.__name__}: {exc}"
    version = getattr(module, "__version__", "unknown")
    path = getattr(module, "__file__", "unknown")
    return f"ok    {name}: {version}  ({path})"


def version_tuple(version: str) -> tuple[int, ...]:
    parts = []
    for chunk in version.split(".")[:3]:
        digits = "".join(c for c in chunk if c.isdigit())
        parts.append(int(digits) if digits else 0)
    return tuple(parts)


def check_below(name: str, exclusive_max: str) -> None:
    """Guard against the LAIF base's /opt/venv shadowing this venv's pins.

    The base image puts its own site-packages on PYTHONPATH ahead of
    /opt/anemoi-venv, so a package pinned here can be silently overridden by a
    newer copy from the base. Only the version actually imported matters.
    """
    module = importlib.import_module(name)
    version = getattr(module, "__version__", "0")
    assert version_tuple(version) < version_tuple(exclusive_max), (
        f"{name} {version} resolved from {module.__file__}; anemoi requires "
        f"{name}<{exclusive_max}. The base image's copy is shadowing "
        "/opt/anemoi-venv (check PYTHONPATH ordering in %environment)"
    )


def check_seed_overflow_fix() -> None:
    """Guard against ecmwf/anemoi-core#1217 (fixed in anemoi-training 0.16.0).

    Before the fix, seed_rnd used base_seed * (model_comm_group_id + 1); with
    base_seed falling back to SLURM_JOB_ID this exceeds 2**32 - 1 after a few
    hundred model groups and one rank crashes at init while the rest hang.
    """
    import pytorch_lightning as pl
    from anemoi.training.distributed import strategy
    from anemoi.training.utils.seeding import SeedContext, derive_seed

    assert getattr(strategy, "derive_seed", None) is derive_seed, (
        "anemoi.training.distributed.strategy does not use derive_seed; "
        "the seed-overflow fix (anemoi-core#1228) is missing"
    )
    seed = derive_seed(2**32 - 1, SeedContext.MODEL, 4095)
    pl.seed_everything(seed, verbose=False)
    print(f"ok    seed overflow fix: derive_seed(2**32-1, MODEL, 4095) = {seed}")


def _read_zip_rows(array, seed: int, columns: int, queue) -> None:
    import numpy as np

    rng = np.random.default_rng(seed)
    failures = 0
    for row in rng.integers(0, array.shape[0], size=500):
        expected = np.arange(row * columns, (row + 1) * columns, dtype="float64")
        try:
            failures += not np.array_equal(array[row], expected)
        except Exception:  # noqa: BLE001
            failures += 1
    queue.put(failures)


def check_zip_store_fork_safe() -> None:
    """Guard against BadZipFile in forked DataLoader workers.

    anemoi-datasets opens a zip dataset once, and forked workers inherit the
    open archive; without patches/anemoi-datasets-zipstore-fork-safe.patch
    their concurrent reads share one file offset and fail.
    """
    import multiprocessing
    import tempfile
    import zipfile
    from pathlib import Path

    import numpy as np
    import zarr
    from anemoi.datasets.usage.store import open_zarr

    rows, columns, workers = 256, 2048, 4
    with tempfile.TemporaryDirectory() as tmp:
        directory = Path(tmp) / "test.zarr"
        data = np.arange(rows * columns, dtype="float64").reshape(rows, columns)
        zarr.open_group(str(directory), mode="w").create_dataset("data", data=data, chunks=(1, columns))
        path = Path(tmp) / "test.zip"
        with zipfile.ZipFile(path, "w", compression=zipfile.ZIP_STORED) as archive:
            for file in sorted(directory.rglob("*")):
                if file.is_file():
                    archive.write(file, file.relative_to(directory).as_posix())

        array = open_zarr(str(path))["data"]
        array[0]  # open the archive in the parent, as the training process does
        context = multiprocessing.get_context("fork")
        queue = context.Queue()
        procs = [
            context.Process(target=_read_zip_rows, args=(array, seed, columns, queue)) for seed in range(workers)
        ]
        for proc in procs:
            proc.start()
        failures = sum(queue.get(timeout=120) for _ in procs)
        for proc in procs:
            proc.join()

    assert failures == 0, (
        f"{failures} of {workers * 500} reads from a zip store failed in forked processes; "
        "the anemoi-datasets zip patch is missing or broken"
    )
    print(f"ok    zip store fork-safe: 0 failed reads of {workers * 500} in {workers} forked readers")


def check_step_loss_not_synced() -> None:
    """Guard patches/anemoi-training-step-loss-no-sync.patch.

    Without it, every training step all-reduces the scalar loss across all
    ranks, which costs tens of milliseconds per step on many nodes.
    """
    import importlib.util

    source = open(importlib.util.find_spec("anemoi.training.train.methods.base").origin).read()
    assert 'name + "_step"' in source and "sync_dist=False" in source, (
        "anemoi-training still syncs the per-step training loss; "
        "the step-loss patch is missing"
    )
    print("ok    per-step training loss is not synced across ranks")


def main() -> None:
    packages = [
        "anemoi.training",
        "anemoi.models",
        "anemoi.graphs",
        "torch_geometric",
        # Imported by the forecaster task, but only declared in the "plotting" extra.
        "anemoi.training.tasks",
        "datashader",
        "zarr",
        "trimesh",
        "pyshtools",
    ]

    print(f"torch: {torch.__version__}")
    print(f"torch.version.hip: {torch.version.hip}")
    assert torch.version.hip is not None, (
        f"torch is not a ROCm build (hip={torch.version.hip}); "
        "a CPU/CUDA wheel was likely pulled in during install"
    )
    print(f"torch.cuda.is_available: {torch.cuda.is_available()}")
    if torch.cuda.is_available():
        print(f"torch.cuda.device_count: {torch.cuda.device_count()}")
        print(f"torch.cuda.device_name.0: {torch.cuda.get_device_name(0)}")

    failed = 0
    for pkg in packages:
        result = check_import(pkg)
        print(result)
        if result.startswith("FAIL"):
            failed += 1

    if failed:
        raise SystemExit(f"{failed} import(s) failed")

    # anemoi-datasets requires zarr<3 and numcodecs<0.16, and anemoi-transform
    # pandas<3; all exist in the base image at newer versions, so assert the
    # pinned ones win.
    check_below("zarr", "3")
    check_below("numcodecs", "0.16")
    check_below("pandas", "3")

    check_seed_overflow_fix()
    check_zip_store_fork_safe()
    check_step_loss_not_synced()


if __name__ == "__main__":
    main()
