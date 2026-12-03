#!/usr/bin/env bash
#SBATCH --job-name=sat3d_setup
#SBATCH --partition=ncpu
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
set -euo pipefail
BASE="${SAT3D_WORK_DIR:?set SAT3D_WORK_DIR to your cluster workspace}"
UV="${UV_BIN:-uv}"
mkdir -p "$BASE"/{envs,models,out,cache/{uv,xdg,tmp}}
export TMPDIR="$BASE/cache/tmp" UV_CACHE_DIR="$BASE/cache/uv" XDG_CACHE_HOME="$BASE/cache/xdg"
module purge
module load Python/3.13.1-GCCcore-14.2.0
[ -d "$BASE/envs/cellpose" ] || "$UV" venv --python "$(which python3)" "$BASE/envs/cellpose"
PY="$BASE/envs/cellpose/bin/python"
"$UV" pip install --python "$PY" torch==2.6.0 torchvision==0.21.0 --index-url https://download.pytorch.org/whl/cu124
"$UV" pip install --python "$PY" -r "$BASE/code/requirements-cx3.txt"
"$PY" -c "import torch, numpy; from cellpose import version; print('torch', torch.__version__, 'cuda', torch.version.cuda, 'cellpose', version, 'numpy', numpy.__version__); assert torch.version.cuda, 'CPU torch installed'"
W="$BASE/models/cpsam_v2"
if [ ! -f "$W" ]; then
  curl -fL --retry 3 -o "$W.part" https://huggingface.co/mouseland/cellpose-sam/resolve/main/cpsam_v2
  mv "$W.part" "$W"
fi
echo "0f1cc3f7ecdd8a037a57c6c48d9d8921391be4cbce3fa9f13c3e3a2e1253c667  $W" | sha256sum -c -
L="$BASE/data/SAT3D_D6.lif"
if [ ! -f "$L" ]; then
  echo "9fbb6661e41fe60bc8c49931bb99ec82b6da938676017d37b55bb8896076c88f  $L.zst" | sha256sum -c -
  zstd -d -q "$L.zst" -o "$L.part" && mv "$L.part" "$L"
fi
echo "19005901b74d77a58788ecdc3bbb0a597a49b453247421507588fd24e00c33ca  $L" | sha256sum -c -
echo "SETUP_EXIT=0 $(date)"
