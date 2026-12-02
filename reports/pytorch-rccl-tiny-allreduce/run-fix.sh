#!/bin/bash
#SBATCH --job-name=tiny-fix
#SBATCH --partition=standard-g
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --time=00:20:00
#SBATCH --output=%x-%j.out
# Looking for what moves a tiny all-reduce out of its slow state (tiny_fix.py),
# and rccl-tests without its warm-up.
#
#   sbatch --account=<project> --nodes=8 run-fix.sh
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

for w in 0 10; do
  echo "=== rccl-tests 4 bytes, warm-up iterations $w"
  srun --cpu-bind="$MASK" singularity exec "$IMAGE" \
    /usr/libexec/rccl-tests/all_reduce_perf -b 4 -e 4 -g 1 -d float -o sum -w $w -n 50 -c 0 -z 1 | grep -E "^ +4 "
done

# cfg | python | extra environment
RUNS=(
  "laif|python|"
  "laif-runtime-connect-0|python|NCCL_RUNTIME_CONNECT=0"
  "upstream|$UPSTREAM_VENV/bin/python|PYTHONPATH= VIRTUAL_ENV=$UPSTREAM_VENV"
  "upstream-runtime-connect-0|$UPSTREAM_VENV/bin/python|PYTHONPATH= VIRTUAL_ENV=$UPSTREAM_VENV NCCL_RUNTIME_CONNECT=0"
)
port=29970
for run in "${RUNS[@]}"; do
  IFS='|' read -r cfg py envs <<< "$run"
  port=$((port + 1))
  echo "=== $cfg"
  srun --cpu-bind="$MASK" singularity exec "$IMAGE" bash -c "
    export BENCH_CFG=$cfg MASTER_PORT=$port $envs
    if [ \"\$SLURM_PROCID\" = 0 ]; then
      $py $HERE/tiny_fix.py 2>&1 | grep -E 'FIX|Error'
    else
      $py $HERE/tiny_fix.py > /dev/null 2>&1
    fi"
done

# Which algorithm and protocol RCCL picks per call, LAIF build, rank 0.
port=$((port + 1))
echo "=== laif tuning log (rank 0, count of each choice)"
srun --cpu-bind="$MASK" singularity exec "$IMAGE" bash -c "
  export BENCH_CFG=laif-tuning MASTER_PORT=$port
  if [ \"\$SLURM_PROCID\" = 0 ]; then
    export NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=TUNING
    python $HERE/tiny_fix.py 2>&1 | grep -E 'FIX|AllReduce' | sed -E 's/^.*(AllReduce)/\1/; s/[0-9.]+ *us//g' | sort | uniq -c | sort -rn | head -20
  else
    python $HERE/tiny_fix.py > /dev/null 2>&1
  fi"
