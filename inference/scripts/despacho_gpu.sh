#!/bin/bash
set -eu -o pipefail
cd "${1:?experiment root}"
if [[ -n "${V2_ENV_SCRIPT:-}" ]]; then source "$V2_ENV_SCRIPT"; fi
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$PWD/.v2-cache/huggingface" TORCH_HOME="$PWD/.v2-cache/torch" XDG_CACHE_HOME="$PWD/.v2-cache/xdg"
export CUDA_CACHE_PATH="$PWD/.v2-cache/cuda" HF_MODULES_CACHE="$PWD/.v2-cache/hf_modules"
export TRITON_CACHE_DIR="$PWD/.v2-cache/triton/${SLURM_JOB_ID:?}" TORCHINDUCTOR_CACHE_DIR="$PWD/.v2-cache/inductor/$SLURM_JOB_ID"
exec "${2:?interpreter}" -m v2.telemetry run --interval "${V2_TELEMETRY_INTERVAL:-3}" --output-dir "$PWD/logs/telemetry" -- "$2" -m v2.dispatch allocated --spec "${3:?specification}"
