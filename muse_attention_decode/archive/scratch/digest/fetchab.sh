#!/bin/bash
# fetchab.sh <job> <name>: wait until done, save log tail to profiles/<name>.<job>.log, print node + A/B table
job=$1; name=$2
until timeout 60 okc status $job --json 2>/dev/null | python3 -c "import json,sys; d=json.load(sys.stdin); sys.exit(0 if d.get('status')=='done' else 1)"; do sleep 45; done
timeout 120 okc status $job --json 2>/dev/null | python3 -c "
import json,sys
d=json.load(sys.stdin); r=d.get('result') or {}
lt = r.get('log_tail') or ''
open('profiles/$name.$job.log','w').write(lt)
print('$name', 'node', (r.get('machine') or {}).get('node','?')[:6], 'speedup', r.get('speedup'))
print('\n'.join(l for l in lt.splitlines() if l.startswith(('AB','decode','verify','ERR'))))
"
