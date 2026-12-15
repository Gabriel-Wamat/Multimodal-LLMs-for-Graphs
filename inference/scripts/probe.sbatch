#!/bin/bash
#SBATCH --job-name=v2-probe
#SBATCH --partition=short-simple
#SBATCH --qos=simple
#SBATCH --nodelist=cluster-node4
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1 TRANSFORMERS_OFFLINE=1 HF_HUB_OFFLINE=1
export HF_HOME="$PWD/.v2-cache/hf" XDG_CACHE_HOME="$PWD/.v2-cache/xdg" TORCH_HOME="$PWD/.v2-cache/torch" TRITON_CACHE_DIR="$PWD/.v2-cache/triton" CUDA_CACHE_PATH="$PWD/.v2-cache/cuda"
echo "node=$(hostname) job=$SLURM_JOB_ID"
nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv
nvidia-smi topo -m
df -h "/tmp" "$PWD"
for p in "$HOME/sistemas-inteligentes-hibridos/.venv-control/bin/python" "$HOME/visior-v145-sam-20261124/.venv/bin/python"; do
 if test -x "$p"; then
 "$p" - <<'PY' || true
import sys,torch,transformers
print(sys.executable, torch.__version__,transformers.__version__,torch.version.cuda,torch.cuda.get_device_name(), flush=True)
for name in ['LlavaOnevisionForConditionalGeneration','Qwen3_5ForConditionalGeneration']:
 try:
  model=getattr(transformers,name)
  print(name,model.__name__)
 except Exception as exc:
  print(name,type(exc).__name__,str(exc)[:450])
PY
 fi
done
