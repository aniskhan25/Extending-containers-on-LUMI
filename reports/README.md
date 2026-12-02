# Reports

Findings from bringing the Anemoi container (anemoi-training 0.18.1 on the LAIF
`u24r72f21m50t211-20261028` base) up to 64 LUMI-G nodes, with drafts and
reproducers for upstream.

| Folder | Problem | Fix here | Upstream |
|---|---|---|---|
| `anemoi-datasets-zipstore/` | Training on a zip dataset crashes at random with `zipfile.BadZipFile`. Forked dataloader workers share the zip file's offset. | `patches/anemoi-datasets-zipstore-fork-safe.patch` | Issue and PR drafts for ecmwf/anemoi-datasets, with the commit as `0001-*.patch` (against main, with a regression test) |
| `anemoi-core-step-loss-sync/` | anemoi-training all-reduces the training loss on every step | `patches/anemoi-training-step-loss-no-sync.patch` | Issue/PR draft for ecmwf/anemoi-core |
| `pytorch-rccl-tiny-allreduce/` | The first small all-reduce after a pause of 5-10 ms is 8-15x slower, on one node too (MI250X). Also about 12 ms at 64 ranks before the first all-reduce of 16 or more elements | Avoid per-step blocking syncs (the anemoi-training patch) | Not reported: most likely intentional power management. Draft, reproducers and job outputs kept for reference |
| `scaling/` | Tools used for the scaling measurements | - | - |

anemoi-datasets filed as issue ecmwf/anemoi-datasets#860 and PR #861, anemoi-core as issue ecmwf/anemoi-core#1635; the tiny all-reduce slowdown is documented here but not reported.

Scaling result (per-GPU batch 1, 64 nodes / 512 GPUs, efficiency against 1 node):

| | s/step | samples/s | efficiency |
|---|---|---|---|
| `TORCH_DISTRIBUTED_DEBUG=DETAIL` (old job default) | 2.016 | 254 | 22% |
| debug off | 0.710 | 722 | 61% |
| debug off + step-loss patch (current image) | 0.541 | 946 | 80% |

The full tables are in the anemoi-demo ROADMAP.
