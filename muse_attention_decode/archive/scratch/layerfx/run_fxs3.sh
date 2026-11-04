#!/bin/bash
# FXS 3/4 (carveout-matched d16s FX) checks; NO outer flock (harness/run.py locks the GPU itself for benches)
cd /home/ubuntu/okc-work/muse_attention_decode/scratch/layerfx
F=/work/muse_attention_decode/scratch/layerfx/sub_f49fxs3.py
: > tests_fxs3.txt; : > bench_fxs3.txt
docker exec -e MUSE_A_FXS=3 okc bash -lc "cd /work && timeout 2400 python3 /work/muse_decode_layer/dev/run_judge.py /work/muse_decode_layer $F --no-bench" > t_fxs3.log 2>&1
grep -E "^test (PASS|FAIL)|FAILED|Error" t_fxs3.log | cut -c1-160 >> tests_fxs3.txt; echo TESTSDONE >> tests_fxs3.txt
for r in 1 2; do for v in 0 1 3 4; do
  echo "=== round $r MUSE_A_FXS=$v" >> bench_fxs3.txt
  docker exec -e MUSE_A_FXS=$v okc bash -lc "cd /work && timeout 2400 python3 /work/muse_decode_layer/dev/run_judge.py /work/muse_decode_layer $F --no-tests --check-graph --only 'batch=16 ctx=80000 layer=sliding page=1 spread' --reps 100" >> bench_fxs3.txt 2>&1
done; done
echo ALLDONE >> bench_fxs3.txt
