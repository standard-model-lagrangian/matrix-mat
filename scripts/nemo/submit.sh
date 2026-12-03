#!/usr/bin/env bash
# Submit setup -> smoke -> 10-crop grid array on Slurm, each step only if the previous one exits 0.
#   SAT3D_WORK_DIR=/path/to/work bash scripts/nemo/submit.sh [--skip-setup]
set -euo pipefail
cd "$(cd "$(dirname "$0")" && pwd)"
DEP=()
if [ "${1:-}" != "--skip-setup" ]; then
  S0=$(sbatch --parsable setup_env.sbatch); echo "setup $S0"; DEP=(--dependency=afterok:"$S0")
fi
S1=$(sbatch --parsable "${DEP[@]}" cpsam_tune.sbatch smoke); echo "smoke $S1"
S2=$(sbatch --parsable --dependency=afterok:"$S1" --array=0-9%5 cpsam_tune.sbatch grid); echo "grid $S2"
