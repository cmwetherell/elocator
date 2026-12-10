#!/bin/bash
# Keeps an autoscaler alive across network drops: restart it until the job reports all chunks done or the deadline passes.
# usage: autoscale_retry.sh JOB DEADLINE_EPOCH -- <autoscale args>
JOB=$1; DEADLINE=$2; shift 3; cd "$(dirname "$0")/../../.."
while [ "$(date +%s)" -lt "$DEADLINE" ]; do
  python3 research/fleet/efleet.py status "$JOB" 2>/dev/null | head -1 | grep -qE ": ([0-9]+)/\1 done" && { echo "$(date) job done"; exit 0; }
  python3 research/fleet/efleet.py autoscale "$JOB" "$@"; echo "$(date) autoscaler exited ($?); retrying in 60 s"; sleep 60
done
echo "$(date) deadline reached"
