#!/bin/bash
set -euo pipefail
cd "${SLURM_SUBMIT_DIR:?}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
if [[ ${1:-} == all ]]; then
    failures=0
    for overlay in modern custom legacy font legacy-import zero; do
        "$HOME/sistemas-inteligentes-hibridos/.venv-control/bin/python" -m v2.environments "$overlay" || failures=1
    done
    exit "$failures"
fi
exec "$HOME/sistemas-inteligentes-hibridos/.venv-control/bin/python" -m v2.environments "$@"
