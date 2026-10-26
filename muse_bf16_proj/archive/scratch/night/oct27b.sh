#!/bin/bash
# Oct 27 00:00 UTC: once the daily limits reset, submit the scored run, then the check runs (no waiting on results),
# retrying a submission that hits the per-account rate limit (429) or any transient error.
# Job ids go to scratch/night/oct27_jobs.txt (one "<label> <json>" line per submission).
cd /home/ubuntu/okc-work/muse_bf16_proj
OUT=scratch/night/oct27_jobs.txt
left() { okc problems --json 2>/dev/null | python3 -c "
import json, sys
d = json.load(sys.stdin)
for p in d['problems']:
    if p['name'] == 'muse_bf16_proj': print(p['limits']['$1']['left'])" 2>/dev/null; }
sub() {   # sub <label> <cmd...>: retry until the output has a job id (max 20 tries)
  local label=$1; shift
  for i in $(seq 1 20); do
    r=$("$@" 2>&1 | tr '\n' ' ')
    if echo "$r" | grep -qE '"(job|id|job_id)"[[:space:]]*:[[:space:]]*"[0-9a-f]{8,}'; then echo "$label $r" >> $OUT; return; fi
    echo "retry $label $i: ${r:0:200}" >> scratch/night/oct27_retries.txt
    sleep 20
  done
  echo "$label FAILED $r" >> $OUT
}
until [ "$(left scored)" != "" ] && [ "$(left scored)" -gt 0 ]; do sleep 30; done
echo "reset seen $(date -u)" >> $OUT
SC=${SCORED:-sub_v72.py}
sub "scored_$(basename $SC .py)" okc submit $SC --no-wait --json
for f in $CHECKS; do
  until [ "$(left checks)" != "" ] && [ "$(left checks)" -gt 0 ]; do sleep 30; done
  sub "check_$(basename $f .py)" okc check $f --no-wait --json
  sleep 7
done
echo "done $(date -u)" >> $OUT
