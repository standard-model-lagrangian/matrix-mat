#!/usr/bin/env bash
#SBATCH --job-name=sat3d_ft30
#SBATCH --partition=ga100
#SBATCH --gres=gpu:a100_sxm4_80g:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
# 30-epoch lr=1e-5 fine-tuning sweep (saves ep10, ep20, ep30 checkpoints) + full-context eval with the frozen
# cpsam_v2 scored through the same path (the Dec 2026 run used --eval-context crop and no frozen baseline):
#   0: foldA_lr1e5 (5 tune -> 5 test)
#   1: foldB_lr1e5 (5 test -> 5 tune)
#   2: split82_lr1e5 (8 train -> 2 heldout: ER_dense_ER-1, VM_dense_VM-2)
# Optional: GT_TAG=neutral trains/evaluates on the neutral re-annotation (crops/<id>/gt_nuclei_neutral.tif;
# sync it to $BASE/tuning/crops first). Unset = the original, anchored GT.
set -euo pipefail

EXPS=(foldA_lr1e5 foldB_lr1e5 split82_lr1e5)
IDX="${SLURM_ARRAY_TASK_ID:?submit as --array=0-2}"
EXP="${EXPS[$IDX]}"

BASE="${SAT3D_WORK_DIR:?set SAT3D_WORK_DIR to your cluster workspace}"
JOB_TMP="/tmp/${SLURM_JOB_ID}_${IDX}_sat3d_ft30"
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

echo "job ${SLURM_JOB_ID} task ${IDX} exp=${EXP} on $(hostname) $(date)"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "no GPU"

python -B cpsam_finetune.py "$LIF" \
  --tuning "$BASE/tuning" \
  --model-path "$BASE/models/cpsam_v2" \
  --out "$BASE/out/finetune_ep30/$EXP" \
  --exp "$EXP" \
  --diameter 11 \
  --norm p1-99.95 \
  --epochs 30 \
  --save-every 10 \
  --batch-size 8 \
  --eval-batch-size 32 \
  --eval-context full \
  ${GT_TAG:+--gt-tag "$GT_TAG"} \
  --include-frozen

echo "done ${EXP} $(date)"
