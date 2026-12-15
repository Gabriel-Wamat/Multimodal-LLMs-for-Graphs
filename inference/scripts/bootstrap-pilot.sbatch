#!/bin/bash
#SBATCH --job-name=v2-prefetch-pilot
#SBATCH --partition=install
#SBATCH --qos=simple
#SBATCH --time=00:30:00
#SBATCH --mem=8G
#SBATCH --cpus-per-task=4
#SBATCH --output=logs/%x-%j.log
set -eu -o pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1
export HF_HOME="$PWD/.v2-cache/hf" HF_HUB_DISABLE_XET=1 HF_HUB_DISABLE_TELEMETRY=1
export XDG_CACHE_HOME="$PWD/.v2-cache/xdg"
p="$HOME/sistemas-inteligentes-hibridos/.venv-control/bin/python"
"$p" -m v2.models fetch --repo-id llava-hf/llava-onevision-qwen2-0.5b-ov-hf --revision 74dd0bf867a4cda7950c17663794267c60cf4b40
"$p" -m v2.models fetch --repo-id Qwen/Qwen3.5-0.8B --revision 2fc06364715b967f1860aea9cf38778875588b17
