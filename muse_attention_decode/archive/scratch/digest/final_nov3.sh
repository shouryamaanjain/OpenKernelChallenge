#!/bin/bash
# Build + validate tonight's scored file: final_nov3.sh <out.py> <tag> FLAG=VALUE ...   (base sub_v576.py)
#   1. setflags -> out.py (module tag), 2. compile (no GPU), 3. stress all 12 scored shapes x 4 seeds x 2 reps (GPU lock),
#   4. print the flag lines; submission itself stays manual: okc submit <out.py> --json  (only at/after 16:00 UTC)
set -e
cd /home/ubuntu/okc-work/muse_attention_decode
out=$1; tag=$2; shift 2
python3 scratch/setflags.py sub_v576.py $out "$@" tag=$tag
grep -q "make_ab\|_ab()" $out && { echo "REFUSING: A/B code in $out"; exit 1; } || true
grep -n "^Q_PIPE = " $out | grep -q "False" || { echo "REFUSING: Q_PIPE must be False"; exit 1; }
docker exec okc bash -lc "cd /work/muse_attention_decode && python3 scratch/compile_only.py /work/muse_attention_decode/$out" 2>&1 | grep -E "error|compiled"
docker exec okc bash -lc "cd /work/muse_attention_decode && flock /work/.gpu.lock timeout 1200 python3 scratch/hsb/stress.py /work/muse_attention_decode/$out 0,1,2,3,4,5,6,7,8,9,10,11 4" 2>&1 | tail -2
for a in "$@"; do k=${a%%=*}; grep -n "^$k\b\|; $k = " $out | head -1; done
ls -la $out
