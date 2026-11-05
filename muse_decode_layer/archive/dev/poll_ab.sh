#!/bin/bash
# usage: bash dev/poll_ab.sh abNNN ...  -> waits for each probe's check job and prints its AB lines
cd /home/ubuntu/okc-work/muse_decode_layer
for p in "$@"; do
  until grep -q "CHECK sub_$p.py" dev/nov4_jobids.txt; do sleep 20; done
  J=$(grep "CHECK sub_$p.py" dev/nov4_jobids.txt | tail -1 | awk '{print $NF}')
  until timeout 60 okc status $J --json 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if d.get('status') in ('done','failed','error','timeout') else 1)"; do sleep 30; done
  echo "== $p $J $(date -u +%H:%M)"
  timeout 60 okc status $J --json 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin); r=d.get('result') or {}
print(d.get('status'), r.get('status'), (r.get('error') or '')[:300])
for l in (r.get('log_tail') or '').split('\n'):
    if l.startswith('AB') and 'starts' not in l and 'done' not in l: print(l[:220])
"
done
