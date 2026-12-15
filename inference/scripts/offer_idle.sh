#!/bin/bash
set -euo pipefail
# Slurm starts neutral offers with --export=NONE. Apuana installs its clients
# in /usr/local/bin, outside the batch shell's default PATH on compute nodes.
export PATH=/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin
cd "${1:?isolated V2 root}"
export PYTHONDONTWRITEBYTECODE=1 PYTHONNOUSERSITE=1
exec python3 -m v2.offers on-node --folder "${2:?neutral resource token}"
