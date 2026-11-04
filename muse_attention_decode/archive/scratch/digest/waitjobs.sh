#!/bin/bash
# wait until any of the given job ids is done; print which
ids="$@"
while true; do
  out=$(timeout 60 okc jobs --json 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin); rows = d if isinstance(d,list) else d.get('jobs',d)
ids=sys.argv[1:]
done=[r['job_id'] for r in rows if r['job_id'] in ids and r['status']=='done']
print(' '.join(done))
" $ids)
  if [ -n "$out" ]; then echo "DONE: $out"; date -u; exit 0; fi
  sleep 120
done
