#!/bin/bash
# exp55 (mq EARLY twins): one isolation process per new candidate (exactness at m=32 and nearby m), then an H100
# judge-style A/B vs the picks (pairtest.py holds the GPU lock itself)
cd /work/muse_bf16_proj
until grep -q EXP55_BUILD_DONE scratch/runs34/build_exp55.log 2>/dev/null; do sleep 5; done
run() { flock /work/.gpu.lock timeout 600 python scratch/runs34/one_cand.py "$@" 2>&1 | grep -E 'OK|BAD|PASS|FAIL|rror|Traceback|Killed' | tail -3; echo "rc=$?"; }
for m in 32 24 17; do
  run scratch/runs34/exp55.py pooler $m "('mq', 4, 1, 8, 2, 8, 1, 262400)"
  run scratch/runs34/exp55.py o $m "('mq', 4, 1, 4, 2, 4, 1, 393472)"
  run scratch/runs34/exp55.py o $m "('mq', 4, 1, 4, 2, 4, 1, 394496)"
done
echo ISO_DONE
P=scratch/runs33/pairtest.py
timeout 900 python $P scratch/runs34/exp55.py pooler:32 "decode 32" "('mq', 4, 1, 8, 2, 8, 1, 256)" "('mq', 4, 1, 8, 2, 8, 1, 262400)" 2>&1 | tail -3
timeout 900 python $P scratch/runs34/exp55.py o:32 "decode 32" "('mq', 4, 1, 4, 2, 4, 1, 131328)" "('mq', 4, 1, 4, 2, 4, 1, 393472)" "('mq', 4, 1, 4, 2, 4, 1, 66816)" "('mq', 4, 1, 4, 2, 4, 1, 394496)" 2>&1 | tail -3
echo PAIR_DONE
