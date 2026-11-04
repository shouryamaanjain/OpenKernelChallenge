#!/bin/bash
# waits for run_fxs3.sh, then: tests + v1s graph-checked benches for MUSE_LV8_CM 0/1 (sub_f49cm.py); NO outer flock
cd /home/ubuntu/okc-work/muse_attention_decode/scratch/layerfx
until grep -q ALLDONE bench_fxs3.txt 2>/dev/null; do sleep 20; done
F=/work/muse_attention_decode/scratch/layerfx/sub_f49cm.py
: > tests_cm.txt; : > bench_cm.txt
docker exec -e MUSE_LV8_CM=1 -e MUSE_LV8_VAR=67 okc bash -lc "cd /work && timeout 2400 python3 /work/muse_decode_layer/dev/run_judge.py /work/muse_decode_layer $F --no-bench" > t_cm.log 2>&1
grep -E "^test (PASS|FAIL)|FAILED|Error" t_cm.log | cut -c1-160 >> tests_cm.txt; echo TESTSDONE >> tests_cm.txt
for r in 1 2; do for v in 0 1; do
  echo "=== round $r MUSE_LV8_CM=$v" >> bench_cm.txt
  docker exec -e MUSE_LV8_CM=$v okc bash -lc "cd /work && timeout 2400 python3 /work/muse_decode_layer/dev/run_judge.py /work/muse_decode_layer $F --no-tests --check-graph --only 'batch=1 ctx=80000 layer=sliding page=1 q_len=8' --reps 100" >> bench_cm.txt 2>&1
done; done
echo ALLDONE >> bench_cm.txt
