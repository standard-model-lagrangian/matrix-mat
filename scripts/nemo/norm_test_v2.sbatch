#!/usr/bin/env bash
#SBATCH --job-name=sat3d_norm2
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:30:00
#SBATCH --output=logs/%x_%A_%a.out
# Phase 2 screen: 4 stacks x 5 nonlinear/unmix/cellprob configs -> out/normtest_v2/<cfg>/
set -euo pipefail
MODE="${1:?usage: norm_test_v2.sbatch stacks|report}"
BASE="${SAT3D_WORK_DIR:?set SAT3D_WORK_DIR to your cluster workspace}"
STACKS=(E-1 E-5 ER-1 VH-2)
CFGS=(p9995_d11_cp15 g16_d11_cp05 g20_d11_cp0 f15_d11_cp05 unmix_g14_d11_cp05)
JOB_TMP="/tmp/${SLURM_JOB_ID}_${SLURM_ARRAY_TASK_ID:-0}_sat3d"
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
    T="${SLURM_ARRAY_TASK_ID:?run stacks as an array 0-19}"
    S="${STACKS[$((T / 5))]}"
    C="${CFGS[$((T % 5))]}"
    case "$C" in
      p9995_d11_cp15)     EXTRA=(--norm p1-99.95 --diameter 11 --cellprob 1.5) ;;
      g16_d11_cp05)       EXTRA=(--norm g1.6 --diameter 11 --cellprob 0.5) ;;
      g20_d11_cp0)        EXTRA=(--norm g2.0 --diameter 11 --cellprob 0.0) ;;
      f15_d11_cp05)       EXTRA=(--norm f15 --diameter 11 --cellprob 0.5) ;;
      unmix_g14_d11_cp05) EXTRA=(--norm unmix-g1.4 --diameter 11 --cellprob 0.5) ;;
      *) echo "unknown cfg $C" >&2; exit 2 ;;
    esac
    echo "stack $S cfg $C (${EXTRA[*]})"
    python -B segment_lif_3d.py "$LIF" -o "$BASE/out/normtest_v2/$C" --series "$S" --index 0 --targets nuclei \
      "${EXTRA[@]}" --model-path "$BASE/models/cpsam_v2" --batch-size 32 --overwrite ;;
  report)
    python -B norm_report.py "$LIF" --runs "$BASE/out/normtest_v2" --out "$BASE/out/normtest_v2/report" \
      --stacks "${STACKS[@]}" --configs "${CFGS[@]}" --production "$BASE/masks" ;;
  *) echo "unknown mode $MODE" >&2; exit 2 ;;
esac
echo "done $(date)"
