#!/usr/bin/env bash
# ch0 normalisation test on Slurm: 16 stack runs (GPU) -> CPU report, and the 10-crop norm grid (GPU) in parallel.
#   SAT3D_WORK_DIR=/path/to/work bash scripts/nemo/submit_norm.sh [stacks|grid|all]   (default all)
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)"
WHAT="${1:-all}"
if [ "$WHAT" = stacks ] || [ "$WHAT" = all ]; then
  A=$(sbatch --parsable --array=0-15%8 norm_test.sbatch stacks); echo "stacks $A"
  R=$(sbatch --parsable --dependency=afterok:"$A" --partition=ncpu --gres=none --cpus-per-task=4 --mem=32G \
      --time=00:45:00 norm_test.sbatch report); echo "report $R"
fi
if [ "$WHAT" = grid ] || [ "$WHAT" = all ]; then
  G=$(sbatch --parsable --array=0-9%5 --time=08:00:00 norm_test.sbatch grid); echo "grid $G"
fi
