#!/bin/bash
#SBATCH --job-name=tiny-followup
#SBATCH --partition=standard-g
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out
# tiny_followup.py with the LAIF PyTorch and the official wheel (see run-checks.sh).
#
#   sbatch --account=<project> --nodes=8 run-followup.sh
set -uo pipefail
HERE=${SLURM_SUBMIT_DIR:-$PWD}
IMAGE=${IMAGE:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-full-u24r72f21m50t211-20261028_090706.sif}
UPSTREAM_VENV=${UPSTREAM_VENV:-$HERE/venv-upstream}
module purge
module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings
unset SLURM_MEM_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_NODE
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1)
MASK="mask_cpu:7e000000000000,7e00000000000000,7e0000,7e000000,7e,7e00,7e00000000,7e0000000000"

RUNS=(
  "laif|python|"
  "upstream|$UPSTREAM_VENV/bin/python|PYTHONPATH= VIRTUAL_ENV=$UPSTREAM_VENV"
)
port=29950
for run in "${RUNS[@]}"; do
  IFS='|' read -r cfg py envs <<< "$run"
  port=$((port + 1))
  echo "=== $cfg"
  srun --cpu-bind="$MASK" singularity exec "$IMAGE" bash -c "
    export BENCH_CFG=$cfg MASTER_PORT=$port $envs
    if [ \"\$SLURM_PROCID\" = 0 ]; then
      $py $HERE/tiny_followup.py 2>&1 | grep -E 'FOLLOW|Error'
    else
      $py $HERE/tiny_followup.py > /dev/null 2>&1
    fi"
done
