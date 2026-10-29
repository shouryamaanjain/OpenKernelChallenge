#!/bin/bash
# waitjob29.sh <job> <name>: wait for an okc job; save scratch/runs29/<name>.json and the extracted .txt (result lines)
cd /home/ubuntu/okc-work/muse_bf16_proj
job=$1; b=$2
for i in $(seq 1 60); do
  timeout 3500 okc status $job --wait --json > scratch/runs29/$b.json.tmp 2>&1
  if python3 -c "import json,sys; d=json.load(open('scratch/runs29/$b.json.tmp')); r=d.get('result') or {}; sys.exit(0 if (r.get('status') or d.get('status') in ('done','failed','error','timeout')) else 1)" 2>/dev/null; then break; fi
  sleep 30
done
mv scratch/runs29/$b.json.tmp scratch/runs29/$b.json
python3 - scratch/runs29/$b.json > scratch/runs29/$b.txt <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
r = d.get('result') or {}
print(d.get('id') or d.get('job_id'), d.get('status'), r.get('status'), r.get('passed'), r.get('speedup'), r.get('error') or d.get('error'))
for line in (r.get('log_tail') or '').splitlines():
    if line.startswith(('[MB]', '[RZ]', '[M32]', '[MY]', '[M256]', '[PR]', '[OE]', '[QB]', 'P49', 'P2', '[tune]')) or '-END]' in line or 'Traceback' in line or 'Error' in line: print(line)
PY
echo "done $b $(date -u +%T)"
