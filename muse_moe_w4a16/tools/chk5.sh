#!/bin/bash
# full check (all bs) + skewed + fresh stress of several variants under one GPU lock: tools/chk5.sh out.log a.py ...
out=$1; shift
cd /work/muse_moe_w4a16
flock /work/.gpu.lock bash -c '
for f in "$@"; do
  echo "== $f"
  timeout 900 python3 tools/check.py $f 2>&1 | grep -v Warning | grep -E "PASS|FAIL|rror" | grep -v PASS
  timeout 900 python3 tools/check.py $f 2>&1 | grep -v Warning | grep -c PASS
  timeout 600 python3 tools/check.py $f 128 --dist skewed 2>&1 | grep -v Warning | grep -cE "PASS"
  for c in 0 1 2 3 4 5; do timeout 300 python3 tools/freshstress.py $f $c 40 2>&1 | grep -v Warning | tail -1; done
done' _ "$@" > $out 2>&1
echo chkdone >> $out
