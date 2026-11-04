#!/bin/bash
# Nov 5 00:00 UTC batch: probe47 (H200 launch-config costs), PD8 confirmation A/Bs, first v596 scored draws
cd /home/ubuntu/okc-work/muse_attention_decode
sub() { local mode=$1 f=$2 tag=$3; out=$(okc $mode $f --no-wait --json 2>&1); echo "$tag $(echo "$out" | python3 -c 'import sys,json
s=sys.stdin.read()
try:
  d=json.loads(s); print(d.get("job_id") or d.get("id") or d)
except Exception: print("ERR", s[:200])')"; sleep 7; }
sub check sub_probe47.py probe47
sub check sub_ab193.py ab193
sub check sub_ab194.py ab194
for i in 01 02 03 04 05 06; do sub submit scratch/r1105/sub_v7r$i.py v7r$i; done
