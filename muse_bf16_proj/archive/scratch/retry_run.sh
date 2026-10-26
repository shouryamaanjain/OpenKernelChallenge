#!/bin/bash
# retry_run.sh check|submit file: retries on the 429 rate limit, then extracts the useful log lines
cd /home/ubuntu/okc-work/muse_bf16_proj
out=/tmp/claude-1000/-home-ubuntu-okc-work-muse-bf16-proj/ef5f949b-25fd-4acd-af37-1d748425c415/scratchpad/runs
mode=$1; f=$2; b=$(basename $f .py)
[ "$mode" = submit ] && b=submit_$b
for i in $(seq 1 30); do
  timeout 1700 ~/.okc/bin/okc $mode $f --json > $out/$b.json 2>&1
  if grep -q '"status": 429' $out/$b.json; then sleep $((20 + RANDOM % 20)); continue; fi
  break
done
python3 - "$out/$b.json" > $out/$b.txt <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
r = d.get('result') or {}
print(d.get('id'), r.get('status'), r.get('passed'), r.get('speedup'), r.get('error') or d.get('error'))
for line in (r.get('log_tail') or '').splitlines():
    if line.startswith(('P2', '[tune]')): print(line)
PY
