#!/bin/bash
#SBATCH --job-name=tiny-gap
#SBATCH --partition=standard-g
#SBATCH --ntasks-per-node=8
#SBATCH --gpus-per-node=8
#SBATCH --cpus-per-task=7
#SBATCH --time=00:15:00
#SBATCH --output=%x-%j.out
# tiny_gap.py with the LAIF PyTorch, with candidate fixes for the slow state after a gap.
#
#   sbatch --account=<project> --nodes=8 run-gap.sh
set -uo pipefail
HERE=${SLURM_SUBMIT_DIR:-$PWD}
IMAGE=${IMAGE:-/appl/local/laifs/containers/lumi-multitorch-u24r72f21m50t211-20261028_090706/lumi-multitorch-full-u24r72f21m50t211-20261028_090706.sif}
module purge 2>/dev/null
module use /appl/local/laifs/modules
module load lumi-aif-singularity-bindings
unset SLURM_MEM_PER_GPU SLURM_MEM_PER_CPU SLURM_MEM_PER_NODE
export MASTER_ADDR=$(scontrol show hostnames "$SLURM_JOB_NODELIST" | head -1) MASTER_PORT=29990
MASK="mask_cpu:7e000000000000,7e00000000000000,7e0000,7e000000,7e,7e00,7e00000000,7e0000000000"

# cfg | nodes | extra environment. SPIN=k starts k busy-looping processes per
# rank on the rank's own cores, to keep them out of idle states.
RUNS=${RUNS:-"
base|8|
n16|8|TINY_N=16
algo-tree|8|NCCL_ALGO=Tree
proto-simple|8|NCCL_PROTO=Simple
spin4|8|SPIN=4
"}
while IFS='|' read -r cfg nodes envs; do
  [ -z "$cfg" ] && continue
  MASTER_PORT=$((MASTER_PORT + 1))
  echo "=== $cfg: $nodes nodes $envs"
  srun -N "$nodes" -n $((nodes * 8)) --cpu-bind="$MASK" singularity exec "$IMAGE" bash -c "
    export BENCH_CFG=$cfg GAPS_MS=0,50 $envs
    for i in \$(seq \${SPIN:-0}); do python3 -c 'while True: pass' & done
    if [ \"\$SLURM_PROCID\" = 0 ]; then
      python $HERE/tiny_gap.py 2>&1 | grep -E 'GAP|Error'
    else
      python $HERE/tiny_gap.py > /dev/null 2>&1
    fi
    jobs -p | xargs -r kill" < /dev/null
done <<< "$RUNS"
