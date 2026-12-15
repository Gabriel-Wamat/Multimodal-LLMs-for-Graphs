#!/bin/bash
# Run one V2.1 GPU command inside its Slurm allocation: offline caches, per-job compiler caches on
# node-local scratch, GPU telemetry (v2.telemetry forwards USR1/TERM to the work process).
set -eu -o pipefail
cd "${1:?experiment root}"
shift
: "${SLURM_JOB_ID:?run inside a Slurm allocation}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1 HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 TOKENIZERS_PARALLELISM=false
export HF_HOME="$PWD/.v2-cache/huggingface" TORCH_HOME="$PWD/.v2-cache/torch" XDG_CACHE_HOME="$PWD/.v2-cache/xdg"
export HF_MODULES_CACHE="$PWD/.v2-cache/hf_modules" VLLM_NO_USAGE_STATS=1 DO_NOT_TRACK=1
export LANG=C.UTF-8 LC_ALL=C.UTF-8 PYTHONUTF8=1 PYTHONIOENCODING=utf-8
scratch="${TMPDIR:-/tmp}/v21-$SLURM_JOB_ID"
mkdir -p "$scratch"
export CUDA_CACHE_PATH="$scratch/cuda" TRITON_CACHE_DIR="$scratch/triton" TORCHINDUCTOR_CACHE_DIR="$scratch/inductor"
export VLLM_CACHE_ROOT="$scratch/vllm"
python="${1:?interpreter}"
echo "v21 job $SLURM_JOB_ID on $(hostname) at $(date -Is): $*"
nvidia-smi --query-gpu=index,name,memory.total,driver_version --format=csv,noheader || true
"$python" -m v2.telemetry run --interval "${V2_TELEMETRY_INTERVAL:-5}" --output-dir "$PWD/logs/telemetry" -- "$@" &
child=$!
trap 'kill -USR1 "$child" 2>/dev/null || true' USR1
trap 'kill -TERM "$child" 2>/dev/null || true' TERM
set +e
while true; do
  wait "$child"
  code=$?
  kill -0 "$child" 2>/dev/null || break
done
rm -rf "$scratch"
echo "v21 job $SLURM_JOB_ID finished with $code at $(date -Is)"
exit "$code"
