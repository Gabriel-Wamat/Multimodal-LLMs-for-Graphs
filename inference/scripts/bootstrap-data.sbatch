#!/bin/bash
#SBATCH --job-name=v2-data-env
#SBATCH --partition=install
#SBATCH --qos=simple
#SBATCH --time=00:15:00
#SBATCH --mem=3G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
export PIP_CACHE_DIR="$PWD/.v2-cache/pip"
mkdir -p profiles envs
for p in "${V2_DATA_PYTHON:-}" "$HOME/sistemas-inteligentes-hibridos/.venv-analysis/bin/python" "$HOME/sistemas-inteligentes-hibridos/.venv-control/bin/python" "$PWD/envs/parquet/bin/python" /usr/bin/python3; do
 if [[ -x "$p" ]] && "$p" -c 'import pyarrow,pyarrow.parquet; print(pyarrow.__version__)' 2>/dev/null; then
  printf '%s\n' "$p" > profiles/data-python.tmp
  mv profiles/data-python.tmp profiles/data-python.txt
  exit 0
 fi
done
python3 -m venv envs/parquet
envs/parquet/bin/python -m pip install --only-binary=:all: 'pyarrow==18.1.0'
envs/parquet/bin/python -c 'import pyarrow.parquet; print(pyarrow.__version__)'
envs/parquet/bin/python -m pip freeze > profiles/parquet.freeze.txt
printf '%s\n' "$PWD/envs/parquet/bin/python" > profiles/data-python.tmp
mv profiles/data-python.tmp profiles/data-python.txt
