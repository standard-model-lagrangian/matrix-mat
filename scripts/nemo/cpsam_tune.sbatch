#!/usr/bin/env bash
#SBATCH --job-name=sat3d_tune
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=06:00:00
#SBATCH --output=logs/%x_%A_%a.out
# SAT3D_WORK_DIR=/path/to/work sbatch cpsam_tune.sbatch smoke  |  sbatch --array=0-9%5 cpsam_tune.sbatch grid   (mode is positional)
set -euo pipefail
MODE="${1:?usage: cpsam_tune.sbatch smoke|grid}"
BASE="${SAT3D_WORK_DIR:?set SAT3D_WORK_DIR to your cluster workspace}"
JOB_TMP="/tmp/${SLURM_JOB_ID}_sat3d"   # node-local LIF copy so concurrent tasks don't contend on ESS
mkdir -p "$JOB_TMP/mpl"
trap 'rm -rf "$JOB_TMP"' EXIT
cp "$BASE/data/SAT3D_D6.lif" "$JOB_TMP/"
module purge
module load Python/3.13.1-GCCcore-14.2.0
source "$BASE/envs/cellpose/bin/activate"
cd "$BASE/code"
export PYTHONPATH="$BASE/code/src" OMP_NUM_THREADS=8 MKL_NUM_THREADS=8
export CELLPOSE_LOCAL_MODELS_PATH="$BASE/models" MPLCONFIGDIR="$JOB_TMP/mpl" XDG_CACHE_HOME="$BASE/cache/xdg"
echo "job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID:-none} on $(hostname) $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || echo "no GPU"
ARGS=("$JOB_TMP/SAT3D_D6.lif" --crops-json "$BASE/tuning/crops.json" --model-path "$BASE/models/cpsam_v2"
      --batch-size 32 --context full --production-masks "$BASE/masks")
case "$MODE" in
  smoke) python -B cpsam_tune.py grid "${ARGS[@]}" --out "$BASE/out/tuning_smoke_full" --smoke --overwrite ;;
  grid)  python -B cpsam_tune.py grid "${ARGS[@]}" --out "$BASE/out/tuning_grid_full" \
           --index "${SLURM_ARRAY_TASK_ID:?run grid as an array}" ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
echo "done $(date)"
