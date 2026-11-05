#!/bin/bash
# correctness checks of several variants under one GPU lock: tools/chk3.sh out.log a.py b.py ...
out=$1; shift
cd /work/muse_moe_w4a16
flock /work/.gpu.lock bash -c '
for f in "$@"; do
  echo "== $f" 
  timeout 900 python3 tools/check.py $f 2>&1 | grep -v Warning | tail -12
  timeout 600 python3 tools/check.py $f 128 --dist skewed 2>&1 | grep -v Warning | tail -3
done' _ "$@" > $out 2>&1
echo chkdone >> $out
