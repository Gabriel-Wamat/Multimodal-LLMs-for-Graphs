#!/bin/bash
#SBATCH --job-name=v2-scale2
#SBATCH --partition=short-simple
#SBATCH --qos=simple
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --gres=gpu:2
#SBATCH --cpus-per-task=8
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x-%j.log
set -eu -o pipefail
cd "${1:?experiment root}"
campaign="${2:?campaign}"
slug="${3:?catalog slug}"
model_python="${4:?existing model Python}"
shift 4
if [[ -n "${V2_ENV_SCRIPT:-}" ]]; then source "$V2_ENV_SCRIPT"; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$PWD/.v2-cache/huggingface" TORCH_HOME="$PWD/.v2-cache/torch" XDG_CACHE_HOME="$PWD/.v2-cache/xdg"
export TRITON_CACHE_DIR="$PWD/.v2-cache/triton/${SLURM_JOB_ID:?}" TORCHINDUCTOR_CACHE_DIR="$PWD/.v2-cache/inductor/$SLURM_JOB_ID"
exec "$model_python" -m v2.scaling --root "$PWD" --campaign "$campaign" --model "$slug" "$@"
