#!/bin/bash
# small-batch checks + fresh-routing stress (all 6 judge cases) of several variants under one GPU lock:
# tools/chk4.sh out.log a.py b.py ...
out=$1; shift
cd /work/muse_moe_w4a16
flock /work/.gpu.lock bash -c '
for f in "$@"; do
  echo "== $f"
  timeout 600 python3 tools/check.py $f 1,4,8 --seeds 3 2>&1 | grep -v Warning | grep -E "PASS|FAIL|rror" | tail -12
  for c in 0 1 2 3 4 5; do timeout 300 python3 tools/freshstress.py $f $c 60 2>&1 | grep -v Warning | tail -1; done
done' _ "$@" > $out 2>&1
echo chkdone >> $out
