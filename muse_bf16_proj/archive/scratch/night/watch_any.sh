#!/bin/bash
# exit (notify) as soon as any listed job leaves queued/running; print all statuses
cd /home/ubuntu/okc-work/muse_bf16_proj
JOBS="$@"
while true; do
  out=""
  done_any=0
  for j in $JOBS; do
    st=$(okc status $j --json 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); r=d.get('result') or d; print(r.get('status'), (r.get('summary') or {}).get('speedup'))" 2>/dev/null)
    out="$out$j $st\n"
    case "$st" in queued*|running*|"") ;; *) done_any=1;; esac
  done
  if [ $done_any = 1 ]; then date -u; printf "$out"; exit 0; fi
  sleep 120
done
