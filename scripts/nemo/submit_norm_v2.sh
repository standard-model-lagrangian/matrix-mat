#!/usr/bin/env bash
# Phase 2 screen on Slurm: 20 GPU stack runs (4 stacks x 5 configs) -> CPU report.
#   SAT3D_WORK_DIR=/path/to/work bash scripts/nemo/submit_norm_v2.sh
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)"
A=$(sbatch --parsable --array=0-19%8 norm_test_v2.sbatch stacks); echo "stacks $A"
R=$(sbatch --parsable --dependency=afterok:"$A" --partition=ncpu --gres=none --cpus-per-task=4 --mem=32G \
    --time=00:45:00 norm_test_v2.sbatch report); echo "report $R"
