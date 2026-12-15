#!/bin/bash
#SBATCH --job-name=v2-scorer-audit
#SBATCH --partition=short-simple
#SBATCH --qos=simple
#SBATCH --time=00:10:00
#SBATCH --mem=3G
#SBATCH --cpus-per-task=1
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "${V2_ROOT:-$HOME/experimentos/inferencia-graficos-v2}"
read -r interpreter < profiles/data-python.txt
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
exec "$interpreter" -B -m v2.scorer_audit --root "$PWD"
