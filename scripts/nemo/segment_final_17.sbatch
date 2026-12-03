#!/usr/bin/env bash
#SBATCH --job-name=sat3d_final17
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%A_%a.out
# Final 17-stack production run (nuclei reused from p1-99.95/d=11/cp=1.5; whole cells d20/p1-99.9/cp=0/act_nuc):
#   SAT3D_WORK_DIR=/path/to/work sbatch --array=0-16%8 scripts/nemo/segment_final_17.sbatch array [OUT_NAME]
#   SAT3D_WORK_DIR=/path/to/work sbatch --partition=ncpu --gres=none --cpus-per-task=2 --mem=16G --time=00:15:00 scripts/nemo/segment_final_17.sbatch summary [OUT_NAME]
set -euo pipefail

MODE="${1:?usage: segment_final_17.sbatch array|summary}"
OUT_NAME="${2:-full_3d_final}"
BASE="${SAT3D_WORK_DIR:?set SAT3D_WORK_DIR to your cluster workspace}"
JOB_TMP="/tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}_sat3d_final"
mkdir -p "$JOB_TMP/mpl"
trap 'rm -rf "$JOB_TMP"' EXIT
cp "$BASE/data/SAT3D_D6.lif" "$JOB_TMP/"
LIF="$JOB_TMP/SAT3D_D6.lif"

module purge
module load Python/3.13.1-GCCcore-14.2.0
source "$BASE/envs/cellpose/bin/activate"
cd "$BASE/code"

export PYTHONPATH="$BASE/code/src"
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export CELLPOSE_LOCAL_MODELS_PATH="$BASE/models"
export MPLCONFIGDIR="$JOB_TMP/mpl"
export XDG_CACHE_HOME="$BASE/cache/xdg"
export MATRIX_MAT_GIT_COMMIT="$(cat "$BASE/code/GIT_COMMIT" 2>/dev/null || echo unknown)"

echo "job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID:-none} mode=$MODE out=$OUT_NAME on $(hostname) $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU"

COMMON=(
  --targets nuclei cells
  --reuse-nuclei-from "$BASE/out/full_3d_p9995_d11_cp15/masks"
  --norm p1-99.95
  --diameter 11
  --cellprob 1.5
  --cell-diameter 20
  --cell-norm p1-99.9
  --cell-cellprob 0.0
  --cell-channels act_nuc
  --model-path "$BASE/models/cpsam_v2"
)

case "$MODE" in
  array)
    python -B segment_lif_3d.py "$LIF" -o "$BASE/out/$OUT_NAME" \
      --index "${SLURM_ARRAY_TASK_ID:?run array as --array=0-16%8}" "${COMMON[@]}" --batch-size 32 --overwrite ;;
  summary)
    python -B segment_lif_3d.py "$LIF" -o "$BASE/out/$OUT_NAME" --summary-only "${COMMON[@]}" ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac

echo "done $(date)"
