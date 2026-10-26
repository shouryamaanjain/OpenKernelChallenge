#!/bin/bash
# Oct 27 00:00 UTC: once the daily limits reset, submit the scored run, then the check runs (no waiting on results).
# Job ids go to scratch/night/oct27_jobs.txt (one "<label> <json>" line per submission).
cd /home/ubuntu/okc-work/muse_bf16_proj
OUT=scratch/night/oct27_jobs.txt
left() { okc problems --json 2>/dev/null | python3 -c "
import json, sys
d = json.load(sys.stdin)
for p in d['problems']:
    if p['name'] == 'muse_bf16_proj': print(p['limits']['$1']['left'])" 2>/dev/null; }
until [ "$(left scored)" != "" ] && [ "$(left scored)" -gt 0 ]; do sleep 30; done
echo "reset seen $(date -u)" >> $OUT
SC=${SCORED:-sub_v70.py}
echo "scored_$(basename $SC .py) $(okc submit $SC --no-wait --json 2>&1 | tr '\n' ' ')" >> $OUT
for f in ${CHECKS:-probe/probe43.py probe/probe45.py probe/probe44.py probe/probe41.py}; do
  until [ "$(left checks)" != "" ] && [ "$(left checks)" -gt 0 ]; do sleep 30; done
  echo "check_$(basename $f .py) $(okc check $f --no-wait --json 2>&1 | tr '\n' ' ')" >> $OUT
  sleep 5
done
echo "done $(date -u)" >> $OUT
