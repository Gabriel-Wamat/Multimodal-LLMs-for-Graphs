#!/usr/bin/env bash
# Run from the dedicated V2 root after preparing the dataset and the pinned snapshots.
set -euo pipefail
export PYTHONDONTWRITEBYTECODE=1
campaign="${V2_CAMPAIGN:-apuana-pilot-01}"
fetch_py="$HOME/sistemas-inteligentes-hibridos/.venv-control/bin/python"
data_py="$(cat profiles/data-python.txt)"
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=2
while read -r repo revision model_python; do
  opts=(--repo-id "$repo" --revision "$revision" --python "$model_python" --data-python "$data_py" --fetch-python "$fetch_py" --node cluster-node4 --qos simple --partition short-simple --mem 24G --cpus 4 --gpus 1 --campaign-gpus 2 --benchmark-batches 1,2 --repeats "${V2_REPEATS:-3}" --time 04:00:00 --wait-seconds "${V2_WAIT_SECONDS:-14400}" --retain-weights --campaign "$campaign")
  printf 'Calibrating %s\n' "$repo"
  python3 -m v2.scheduler pipeline "${opts[@]}" "$@"
done <<MODELS
Qwen/Qwen3.5-0.8B 2fc06364715b967f1860aea9cf38778875588b17 $HOME/visior-v145-sam-20261124/.venv/bin/python
llava-hf/llava-onevision-qwen2-0.5b-ov-hf 74dd0bf867a4cda7950c17663794267c60cf4b40 $fetch_py
MODELS
