#!/bin/bash
# Build + validate a scored candidate: final_nov4.sh <base.py> <out.py> <tag> FLAG=VALUE ...
#   1. setflags -> out.py (module tag), 2. argcmp vs base (which scored shapes change), 3. compile, 4. stress 12 shapes x 4 seeds
#   x 2 reps (GPU lock), 5. the 16 judge tests. Submission stays manual.
set -e
cd /home/ubuntu/okc-work/muse_attention_decode
base=$1; out=$2; tag=$3; shift 3
python3 scratch/setflags.py $base $out "$@" tag=$tag
grep -q "make_ab\|_ab()" $out && { echo "REFUSING: A/B code in $out"; exit 1; } || true
grep -n "^Q_PIPE = " $out | grep -q "False" || { echo "REFUSING: Q_PIPE must be False"; exit 1; }
docker exec okc bash -lc "cd /work/muse_attention_decode && python3 scratch/argcmp.py /work/muse_attention_decode/$base /work/muse_attention_decode/$out" 2>&1 | grep -E "^[0-9]+ DIFF|ALL SAME|DIFFERENT" | cut -c1-300
docker exec okc bash -lc "cd /work/muse_attention_decode && python3 scratch/compile_only.py /work/muse_attention_decode/$out" 2>&1 | grep -E "error|compiled"
docker exec okc bash -lc "cd /work/muse_attention_decode && flock /work/.gpu.lock timeout 1500 python3 scratch/hsb/stress.py /work/muse_attention_decode/$out 0,1,2,3,4,5,6,7,8,9,10,11 4" 2>&1 | tail -2
echo -n "judge tests passed: "; docker exec okc bash -lc "cd /work && timeout 1200 python3 harness/run.py muse_attention_decode muse_attention_decode/$out --no-bench" 2>&1 | grep -c "test PASS"
for a in "$@"; do k=${a%%=*}; grep -n "^$k\b\|; $k = " $out | head -1; done
ls -la $out
