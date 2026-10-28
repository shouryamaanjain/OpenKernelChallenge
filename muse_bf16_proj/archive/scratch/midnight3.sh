#!/bin/bash
# Oct 29 00:00 UTC: H200 checks for the agents' probes listed in scratch/midnight_list3.txt (one path per line, read at
# 00:00), spaced 8 s apart with 429 retries; each job is then waited for and its [MB] lines (+ tail) saved to
# scratch/runs29/<name>.txt
cd /home/ubuntu/okc-work/muse_bf16_proj
mkdir -p scratch/runs29
while [ "$(date -u +%Y-%m-%d)" != "2026-10-29" ]; do sleep 20; done
sleep 10
for f in $(grep -v '^#' scratch/midnight_list3.txt); do
  b=$(basename $f .py)
  for i in $(seq 1 30); do
    o=$(timeout 180 okc check "$f" --no-wait --json 2>&1)
    if echo "$o" | grep -q -E '429|rate limit|Too Many'; then sleep $((25 + RANDOM % 15)); continue; fi
    break
  done
  job=$(echo "$o" | python3 -c "import json,sys; d=json.load(sys.stdin); print(d.get('id') or d.get('job_id') or d.get('job'))" 2>/dev/null)
  echo "$(date -u +%T) $f -> $job" | tee -a scratch/runs29/jobs.txt
  echo "$o" > scratch/runs29/$b.submit.json
  ( for k in $(seq 1 40); do
      timeout 3500 okc status $job --wait --json > scratch/runs29/$b.json 2>&1
      python3 -c "import json,sys; d=json.load(open('scratch/runs29/$b.json')); r=d.get('result') or {}; sys.exit(0 if r.get('status') or d.get('status') in ('done','failed','error') else 1)" 2>/dev/null && break
      sleep 30
    done
    python3 - scratch/runs29/$b.json > scratch/runs29/$b.txt <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
r = d.get('result') or {}
print(d.get('id') or d.get('job_id'), r.get('status'), r.get('passed'), r.get('speedup'), r.get('error') or d.get('error'))
for line in (r.get('log_tail') or '').splitlines():
    if line.startswith(('[MB]', 'P2', '[tune]', 'RTZ', '[M32]', '[M256]')) or 'MB-END' in line: print(line)
PY
    echo "$(date -u +%T) done $b" >> scratch/runs29/jobs.txt ) &
  sleep 8
done
wait
echo "batch done $(date -u)" >> scratch/runs29/jobs.txt
