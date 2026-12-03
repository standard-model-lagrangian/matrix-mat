#!/usr/bin/env bash
#SBATCH --job-name=sat3d_norm
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%A_%a.out
# ch0 normalisation test (cellpose's default p1-99 blows dim cytoplasmic 405 glow up to nuclear level).
#   sbatch --array=0-15%8 norm_test.sbatch stacks     4 stacks x 4 norms, nuclei only -> out/normtest/<norm>/
#   sbatch --array=0-9%5 --time=08:00:00 norm_test.sbatch grid   norm grid on the 10 tuning crops -> out/tuning_grid_norm
# Mode is positional (never sbatch --export=ALL,VAR=..., jobs get held on Slurm).
set -euo pipefail
MODE="${1:?usage: norm_test.sbatch stacks|grid|report}"
BASE="${SAT3D_WORK_DIR:?set SAT3D_WORK_DIR to your cluster workspace}"
STACKS=(E-1 E-5 ER-1 VH-2)
NORMS=(p1-99 p1-99.9 p1-99.95 bg-255)
JOB_TMP="/tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}_sat3d"   # node-local LIF copy
mkdir -p "$JOB_TMP/mpl"
trap 'rm -rf "$JOB_TMP"' EXIT
cp "$BASE/data/SAT3D_D6.lif" "$JOB_TMP/"
LIF="$JOB_TMP/SAT3D_D6.lif"
module purge
module load Python/3.13.1-GCCcore-14.2.0
source "$BASE/envs/cellpose/bin/activate"
cd "$BASE/code"
export PYTHONPATH="$BASE/code/src" OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}" MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-8}"
export CELLPOSE_LOCAL_MODELS_PATH="$BASE/models" MPLCONFIGDIR="$JOB_TMP/mpl" XDG_CACHE_HOME="$BASE/cache/xdg"
export MATRIX_MAT_GIT_COMMIT="$(cat "$BASE/code/GIT_COMMIT" 2>/dev/null || echo unknown)"
echo "job ${SLURM_JOB_ID} task ${SLURM_ARRAY_TASK_ID:-none} mode $MODE on $(hostname) $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU"
case "$MODE" in
  stacks)
    T="${SLURM_ARRAY_TASK_ID:?run stacks as an array 0-15}"
    S="${STACKS[$((T / 4))]}"; N="${NORMS[$((T % 4))]}"
    echo "stack $S norm $N"
    # --series + --index 0: one stack, no summary race between array tasks
    python -B segment_lif_3d.py "$LIF" -o "$BASE/out/normtest/$N" --series "$S" --index 0 --targets nuclei \
      --norm "$N" --model-path "$BASE/models/cpsam_v2" --batch-size 32 --overwrite ;;
  grid)
    python -B cpsam_tune.py grid "$LIF" --crops-json "$BASE/tuning/crops.json" --model-path "$BASE/models/cpsam_v2" \
      --batch-size 32 --context full --out "$BASE/out/tuning_grid_norm" \
      --index "${SLURM_ARRAY_TASK_ID:?run grid as an array 0-9}" \
      --norm p1-99 p1-99.9 p1-99.95 --diameters 11 13.3 16 --ri 1 --cellprob 0 1 1.5 2 2.5 --smooth 0 1 ;;
  report)
    python -B norm_report.py "$LIF" --runs "$BASE/out/normtest" --out "$BASE/out/normtest/report" \
      --stacks "${STACKS[@]}" --production "$BASE/masks" ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
echo "done $(date)"
