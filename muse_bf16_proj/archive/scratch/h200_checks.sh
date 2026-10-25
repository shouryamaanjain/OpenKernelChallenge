#!/bin/bash
# runs okc check for each given file in parallel; saves json + extracted log lines
cd /home/ubuntu/okc-work/muse_bf16_proj
out=/tmp/claude-1000/-home-ubuntu-okc-work-muse-bf16-proj/ef5f949b-25fd-4acd-af37-1d748425c415/scratchpad/runs
for f in "$@"; do
  b=$(basename $f .py)
  ( timeout 1700 ~/.okc/bin/okc check $f --json > $out/$b.json 2>&1;
    python3 - "$out/$b.json" > $out/$b.txt <<'PY'
import json, sys
d = json.load(open(sys.argv[1]))
r = d.get('result') or {}
print(d.get('id'), r.get('status'), r.get('passed'), r.get('speedup'), r.get('error'))
for line in (r.get('log_tail') or '').splitlines():
    if line.startswith(('P2', '[tune]')): print(line)
PY
  ) &
done
wait
