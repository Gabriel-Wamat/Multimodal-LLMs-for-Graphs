#!/usr/bin/env bash
set -euo pipefail
cd "${1:?experiment root}"
interpreter="${2:?CPU interpreter}"
shift 2
export PYTHONNOUSERSITE=1 PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/.v2-cache/huggingface" HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME="$PWD/.v2-cache/xdg" PIP_CACHE_DIR="$PWD/.v2-cache/pip"
export HF_MODULES_CACHE="$PWD/.v2-cache/hf_modules" TORCH_HOME="$PWD/.v2-cache/torch"
export V2_REUSE_HF_HUBS="${V2_REUSE_HF_HUBS:-$HOME/sistemas-inteligentes-hibridos/.cache/huggingface/hub}"
export TMPDIR="${SLURM_TMPDIR:-$PWD/.v2-cache/tmp}"
mkdir -p "$TMPDIR"
"$interpreter" -c 'from v2.models import require_cpu_job; require_cpu_job()'
exec "$interpreter" "$@"
