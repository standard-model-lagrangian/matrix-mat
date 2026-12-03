#!/usr/bin/env bash
# Submit all 17 z-stacks (nuclei only, p1-99.95 d=11 cp=1.5) -> summary_by_stack.csv on Slurm.
#   SAT3D_WORK_DIR=/path/to/work bash scripts/nemo/submit_full_17.sh [OUT_NAME]
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)"
OUT_NAME="${1:-full_3d_p9995_d11_cp15}"
A=$(sbatch --parsable --array=0-16%8 segment_full_17.sbatch array "$OUT_NAME"); echo "array $A"
S=$(sbatch --parsable --dependency=afterok:"$A" --partition=ncpu --gres=none --cpus-per-task=2 --mem=16G \
    --time=00:20:00 segment_full_17.sbatch summary "$OUT_NAME"); echo "summary $S"
