#!/usr/bin/env bash
#SBATCH --job-name=sat3d_cscreen
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=00:45:00
#SBATCH --output=logs/%x_%A_%a.out
# 6-config x 4-stack whole-cell parameter screen reusing locked p1-99.95/d11/cp1.5 nuclei masks:
#   0: d13_p99_cp0
#   1: d16_p99_cp0
#   2: d16_p999_cp0
#   3: d16_p999_cp05
#   4: d20_p999_cp0
#   5: d16_p999_cp0_actonly
# Submit: SAT3D_WORK_DIR=/path/to/work sbatch --array=0-5 scripts/nemo/cell_screen.sbatch
set -euo pipefail

CFGS=(
  "d13_p99_cp0"
  "d16_p99_cp0"
  "d16_p999_cp0"
  "d16_p999_cp05"
  "d20_p999_cp0"
  "d16_p999_cp0_actonly"
)
ARGS=(
  "--cell-diameter 13.3 --cell-norm p1-99   --cell-cellprob 0.0 --cell-channels act_nuc"
  "--cell-diameter 16   --cell-norm p1-99   --cell-cellprob 0.0 --cell-channels act_nuc"
  "--cell-diameter 16   --cell-norm p1-99.9 --cell-cellprob 0.0 --cell-channels act_nuc"
  "--cell-diameter 16   --cell-norm p1-99.9 --cell-cellprob 0.5 --cell-channels act_nuc"
  "--cell-diameter 20   --cell-norm p1-99.9 --cell-cellprob 0.0 --cell-channels act_nuc"
  "--cell-diameter 16   --cell-norm p1-99.9 --cell-cellprob 0.0 --cell-channels act_only"
)

IDX="${SLURM_ARRAY_TASK_ID:?submit as --array=0-5}"
CFG="${CFGS[$IDX]}"
# shellcheck disable=SC2206
CELL_FLAGS=(${ARGS[$IDX]})

BASE="${SAT3D_WORK_DIR:?set SAT3D_WORK_DIR to your cluster workspace}"
JOB_TMP="/tmp/${SLURM_JOB_ID}_${IDX}_sat3d_cs"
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

echo "job ${SLURM_JOB_ID} task ${IDX} cfg=${CFG} on $(hostname) $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU"

python -B segment_lif_3d.py "$LIF" \
  -o "$BASE/out/cell_screen/$CFG" \
  --series E-1 E-5 ER-1 VH-2 \
  --targets nuclei cells \
  --reuse-nuclei-from "$BASE/out/full_3d_p9995_d11_cp15/masks" \
  --norm p1-99.95 \
  --diameter 11 \
  --cellprob 1.5 \
  --model-path "$BASE/models/cpsam_v2" \
  "${CELL_FLAGS[@]}" \
  --batch-size 32 \
  --overwrite

echo "done ${CFG} $(date)"
