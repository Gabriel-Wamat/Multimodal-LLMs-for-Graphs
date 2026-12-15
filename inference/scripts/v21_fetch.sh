#!/bin/bash
# Download pinned checkpoints one after another inside a single CPU-only Slurm job.
# Each download goes through scripts/fleet_cpu.sh, which refuses to run with any GPU assigned.
set -u
root="${1:?experiment root}"
python="${2:?CPU interpreter}"
shift 2
cd "$root"
for repo in "$@"; do
  echo "$(date -Is) fetch $repo"
  if bash scripts/fleet_cpu.sh "$root" "$python" -m v2.models fetch --repo-id "$repo" --reserve-gib 64 > "logs/v21/fetch-${SLURM_JOB_ID}-${repo//\//--}.log" 2>&1; then
    echo "$(date -Is) ready $repo"
  else
    echo "$(date -Is) FAILED $repo (see logs/v21/fetch-${SLURM_JOB_ID}-${repo//\//--}.log)"
  fi
done
echo "$(date -Is) chain finished"
