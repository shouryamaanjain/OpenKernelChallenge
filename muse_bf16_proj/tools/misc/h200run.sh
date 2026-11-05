#!/bin/bash
# h200run.sh <check|submit> <file.py> <name>: launch an okc run (--no-wait), wait for it, save
# scratch/runs31/<name>.{submit.json,json,txt}; .txt = status line + [tune] / [mqtl] lines + per-shape table (if any)
cd /home/ubuntu/okc-work/muse_bf16_proj
kind=$1; f=$2; b=$3; d=scratch/runs31
# retries: HTTP 429 (rate limit shared by the account's projects: never accepted) always; 5xx only for checks (a 5xx
# after acceptance must not turn one scored run into two)
for a in $(seq 1 25); do
  okc $kind $f --no-wait --json > $d/$b.submit.json 2>&1
  job=$(python3 -c "import json; d=json.load(open('$d/$b.submit.json')); print(d.get('id') or d.get('job_id') or d.get('job') or '')" 2>/dev/null)
  [ -n "$job" ] && break
  if grep -q -E '"status": 429|HTTP 429|rate limit' $d/$b.submit.json || { [ "$kind" = check ] && grep -q -E '"status": 5[0-9][0-9]|HTTP 5[0-9][0-9]' $d/$b.submit.json; }; then
    echo "submit attempt $a: $(head -c 160 $d/$b.submit.json | tr '\n' ' ') at $(date -u +%T), retrying"; sleep $((60 + RANDOM % 30)); continue
  fi
  break
done
echo "launched $kind $f -> job '$job' $(date -u +%T)"
[ -z "$job" ] && { cat $d/$b.submit.json; exit 1; }
for i in $(seq 1 60); do
  timeout 3500 okc status $job --wait --json > $d/$b.json.tmp 2>&1
  if python3 -c "import json,sys; d=json.load(open('$d/$b.json.tmp')); r=d.get('result') or {}; sys.exit(0 if (r.get('status') or d.get('status') in ('done','failed','error','timeout')) else 1)" 2>/dev/null; then break; fi
  sleep 30
done
mv $d/$b.json.tmp $d/$b.json
python3 - $d/$b.json > $d/$b.txt <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
r = d.get('result') or {}
print(d.get('id') or d.get('job_id'), d.get('status'), r.get('status'), r.get('passed'), r.get('speedup'), r.get('error') or d.get('error'))
for line in (r.get('log_tail') or '').splitlines():
    if line.startswith(('[tune]', '[mqtl]', '[occ]', '[rdtl]', '[wqxtl]', '[dyn]', '[tq]', '[tq3]', '[tq4]', '[diag]', '[smtl]', '[pltl]', '[owtl]', '[smsp]', 'submission prepare')) or 'Traceback' in line or 'Error' in line or 'FAIL' in line: print(line)
loads = {}
for x in (r.get('records') or []):
    if x.get('event') == 'setup': print("SETUP prepare_s", x.get('prepare_s'), x.get('status'), x.get('error'))
    if x.get('event') == 'test' and x.get('status') != 'pass': print("TEST", json.dumps(x)[:300])
    if x.get('event') == 'benchmark':
        c = x['case']; us = x['median_ns'] / 1e3; bl = x['baseline_ns'] / 1e3
        loads.setdefault(c['load'], [0.0, 0.0])
        loads[c['load']][0] += us; loads[c['load']][1] += bl
        print(f"SHAPE {c['load']:10s} {c['layer']:9s} m={c['m']:<4d} ours {us:7.2f} sglang {bl:7.2f} x{x['speedup']:.3f}")
for k, (u, b) in loads.items(): print(f"LOAD {k:10s} ours {u:7.2f} sglang {b:7.2f} x{b / u:.3f}")
PY
echo "done $b $(date -u +%T)"
