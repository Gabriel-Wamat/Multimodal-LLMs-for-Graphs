#!/bin/bash
#SBATCH --job-name=v2-blob-audit
#SBATCH --partition=install
#SBATCH --qos=simple
#SBATCH --time=00:25:00
#SBATCH --mem=3G
#SBATCH --cpus-per-task=2
#SBATCH --output=logs/%x-%j.log
set -euo pipefail
cd "${V2_ROOT:-$HOME/experimentos/inferencia-graficos-v2}"
exec bash scripts/fleet_cpu.sh "$PWD" "$HOME/sistemas-inteligentes-hibridos/.venv-control/bin/python" -B -m v2.blob_audit --root "$PWD"
