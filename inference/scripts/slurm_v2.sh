#!/bin/bash
set -eu -o pipefail
cd "$1"
if [[ -n "${V2_ENV_SCRIPT:-}" ]]; then source "$V2_ENV_SCRIPT"; fi
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/.v2-cache/huggingface"
export TORCH_HOME="$PWD/.v2-cache/torch"
export XDG_CACHE_HOME="$PWD/.v2-cache/xdg"
export CUDA_CACHE_PATH="$PWD/.v2-cache/cuda" HF_MODULES_CACHE="$PWD/.v2-cache/hf_modules"
export TRITON_CACHE_DIR="$PWD/.v2-cache/triton/${SLURM_JOB_ID:-local}"
export TORCHINDUCTOR_CACHE_DIR="$PWD/.v2-cache/inductor/${SLURM_JOB_ID:-local}"
export TOKENIZERS_PARALLELISM=false
if [[ -n "${SLURM_TMPDIR:-}" ]]; then export TMPDIR="$SLURM_TMPDIR"; fi
stage=$("$2" -c 'import json,sys; print(json.load(open(sys.argv[1]))["stage"])' "$3")
case "$stage" in
    smoke|bench|production)
        export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1
        exec "$2" -m v2.telemetry run --interval "${V2_TELEMETRY_INTERVAL:-3}" --output-dir "$PWD/logs/telemetry" -- "$2" -m v2.scheduler execute --spec "$3"
        ;;
    *) exec "$2" -m v2.scheduler execute --spec "$3" ;;
esac
