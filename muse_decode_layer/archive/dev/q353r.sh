#!/bin/bash
cd /work/muse_decode_layer
for f in sub_v352k.py sub_v353k.py sub_v352k.py sub_v353k.py; do
  echo "=== $f $(date -u +%H:%M:%S)"
  python3 dev/run_judge.py /work/muse_decode_layer $f --no-tests --sub-only 2>&1 | grep -E "^load" | cut -c1-200
done > dev/q353t.log 2>&1
echo DONE >> dev/q353t.log
python3 dev/robust_sweep.py sub_v353k.py > dev/q353_sweep.log 2>&1
echo DONE >> dev/q353_sweep.log
MUSE_LT_SEARCH=0 python3 dev/seed_robust.py sub_v353k.py 1,7,12345,99991,31337,2024 > dev/q353_seeds.log 2>&1
echo DONE >> dev/q353_seeds.log
flock /work/.gpu.lock python3 dev/run_judge.py /work/muse_decode_layer sub_ab142.py --no-bench > dev/q142.log 2>&1
echo DONE >> dev/q142.log
