#!/bin/bash
#SBATCH --job-name=tiny-allreduce
#SBATCH --partition=standard-g
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --time=00:12:00
#SBATCH --output=%x-%j.out
# Tiny all-reduce latency through PyTorch versus rccl-tests, same RCCL library.
#
#   sbatch --account=<project> --nodes=8 run-tiny-modes.sh
#
# CONTAINER: an image with PyTorch (default: the LAIF base image, whose
# system Python has PyTorch). LAIF_IMAGE provides rccl-tests.
set -uo pipefail
HERE=${SLURM_SUBMIT_DIR:-$PWD}
LAIF_IMAGE=${LAIF_IMAGE:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-full-u24r72f21m50t211-20261028_090706.sif}
CONTAINER=${CONTAINER:-$LAIF_IMAGE}
PYTHON=${PYTHON:-python}
module purge
module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings
unset SLURM_MEM_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_NODE
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
MASK="mask_cpu:7e000000000000,7e00000000000000,7e0000,7e000000,7e,7e00,7e00000000,7e0000000000"

for z in 1 0; do
  echo "=== rccl-tests all_reduce_perf, blocking=$z"
  srun --cpu-bind="$MASK" singularity exec "$LAIF_IMAGE" \
    /usr/libexec/rccl-tests/all_reduce_perf -b 4 -e 64 -f 2 -g 1 -d float -o sum -w 10 -n 50 -c 0 -z $z
done

port=29800
for cfg in default hp0; do
  case $cfg in default) envs="" ;; hp0) envs="TORCH_NCCL_HIGH_PRIORITY=0" ;; esac
  port=$((port + 1))
  echo "=== torch $cfg: $envs"
  srun --cpu-bind="$MASK" singularity exec "$CONTAINER" bash -c "
    export BENCH_CFG=$cfg MASTER_PORT=$port $envs
    if [ \"\$SLURM_PROCID\" = 0 ]; then
      exec $PYTHON $HERE/tiny_modes.py 2>&1 | grep -E 'TINY|Error'
    else
      exec $PYTHON $HERE/tiny_modes.py > /dev/null 2>&1
    fi"
done
