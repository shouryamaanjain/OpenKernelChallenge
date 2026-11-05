#!/bin/bash
# correctness suite for a submission: check (normal + skewed), judge-like fresh stress on the 6 cases, alternating stress
# usage (inside the container): bash tools/suite.sh sub.py
S=$1
echo "== $S"
flock /work/.gpu.lock timeout 900 python3 tools/check.py $S 2>&1 | grep -v Warning | grep -c -i "ok\|pass"
flock /work/.gpu.lock timeout 900 python3 tools/check.py $S 8,16,32,128 --dist skewed 2>&1 | grep -v Warning | grep -c -i "ok\|pass"
flock /work/.gpu.lock timeout 900 python3 tools/check.py $S 2>&1 | grep -v Warning | grep -i -E "fail|error|nan" | head -5
for c in 0 1 2 3 4 5; do flock /work/.gpu.lock timeout 900 python3 tools/freshstress.py $S $c 40 1 2>&1 | grep -v Warning | grep -E "DONE|FAIL|nan|Error" | tail -2; done
flock /work/.gpu.lock timeout 900 python3 tools/altstress.py $S 60 2>&1 | grep -v Warning | tail -2
echo chkdone
