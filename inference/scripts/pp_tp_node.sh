#!/usr/bin/env bash
set -euo pipefail
interpreter=${1:?python}
cd "${2:?experiment root}"
out=${3:?diagnostic output}
shift 3
entry=v2.distributed_probe
if [[ ${1:-} == --zero-reference ]]; then
    entry=v2.zero_reference
    shift
fi
export HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1 HF_DATASETS_OFFLINE=1 VLLM_NO_USAGE_STATS=1
export HF_MODULES_CACHE="$PWD/.v2-cache/modules" VLLM_CACHE_ROOT="$PWD/.v2-cache/vllm"
export TMPDIR="${SLURM_TMPDIR:-$PWD/.v2-cache/tmp}" PYTHONDONTWRITEBYTECODE=1
mkdir -p "$TMPDIR"
master=$(scontrol show hostnames "${SLURM_JOB_NODELIST:?}" | head -1)
port=$((20000 + SLURM_JOB_ID % 30000))
set +e
"$interpreter" -m torch.distributed.run --nnodes=2 --nproc-per-node=2 --max-restarts=0 \
    --node-rank="${SLURM_NODEID:?}" --master-addr="$master" --master-port="$port" \
    --module "$entry" _rank --root "$PWD" --out "$out" "$@"
rc=$?
if (( rc != 0 )) && [[ -f "$out/.resume-$SLURM_JOB_ID" ]]; then exit 75; fi
exit "$rc"
