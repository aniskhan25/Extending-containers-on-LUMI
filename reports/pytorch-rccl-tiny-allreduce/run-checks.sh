#!/bin/bash
#SBATCH --job-name=tiny-checks
#SBATCH --partition=standard-g
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --time=00:25:00
#SBATCH --output=%x-%j.out
# Is the slow tiny all-reduce specific to the LAIF PyTorch build?
#
#   sbatch --account=<project> --nodes=8 run-checks.sh
#
# Runs tiny_checks.py with the LAIF PyTorch (eager, lazy, non-blocking comms)
# and with the official torch 2.11.0+rocm7.2 wheel in UPSTREAM_VENV (its own
# RCCL, then the container's RCCL preloaded), all in the same container and
# environment. rccl-tests is the reference. The container sets PYTHONPATH to
# its own site-packages, so the upstream runs clear it.
#
# Create the venv once, on a login node:
#   singularity exec $IMAGE python3 -m venv venv-upstream
#   singularity exec $IMAGE env PYTHONPATH= venv-upstream/bin/pip install \
#     torch==2.11.0 --index-url https://download.pytorch.org/whl/rocm7.2
set -uo pipefail
HERE=${SLURM_SUBMIT_DIR:-$PWD}
IMAGE=${IMAGE:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-full-u24r72f21m50t211-20261028_090706.sif}
UPSTREAM_VENV=${UPSTREAM_VENV:-$HERE/venv-upstream}
CONTAINER_RCCL=/opt/rocm-7.2.4/lib/librccl.so.1
module purge
module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings
unset SLURM_MEM_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_NODE
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
MASK="mask_cpu:7e000000000000,7e00000000000000,7e0000,7e000000,7e,7e00,7e00000000,7e0000000000"

echo "=== rccl-tests all_reduce_perf"
srun --cpu-bind="$MASK" singularity exec "$IMAGE" \
  /usr/libexec/rccl-tests/all_reduce_perf -b 4 -e 64 -f 2 -g 1 -d float -o sum -w 10 -n 50 -c 0 -z 1

# cfg | python | extra environment
RUNS=(
  "laif-eager|python|"
  "laif-lazy|python|LAZY=1"
  "laif-nonblocking|python|TORCH_NCCL_USE_COMM_NONBLOCKING=1"
  "upstream-own-rccl|$UPSTREAM_VENV/bin/python|PYTHONPATH= VIRTUAL_ENV=$UPSTREAM_VENV"
  "upstream-laif-rccl|$UPSTREAM_VENV/bin/python|PYTHONPATH= VIRTUAL_ENV=$UPSTREAM_VENV LD_PRELOAD=$CONTAINER_RCCL"
)
port=29900
for run in "${RUNS[@]}"; do
  IFS='|' read -r cfg py envs <<< "$run"
  port=$((port + 1))
  echo "=== $cfg: $envs"
  srun --cpu-bind="$MASK" singularity exec "$IMAGE" bash -c "
    export BENCH_CFG=$cfg MASTER_PORT=$port $envs
    if [ \"\$SLURM_PROCID\" = 0 ]; then
      export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT,NET
      $py $HERE/tiny_checks.py 2>&1 | grep -E 'CHECK|NET/|RCCL version|Error|error' | sort -u | head -20
    else
      $py $HERE/tiny_checks.py > /dev/null 2>&1
    fi"
done
