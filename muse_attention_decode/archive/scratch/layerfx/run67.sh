#!/bin/bash
# tests + sliding-shape benches for sub_f49fxs67.py; NO outer flock (the harness takes /work/.gpu.lock itself for benches)
cd /home/ubuntu/okc-work/muse_attention_decode/scratch/layerfx
F=/work/muse_attention_decode/scratch/layerfx/sub_f49fxs67.py
: > tests67.txt
for cfg in "0 3" "1 67" "2 67"; do set -- $cfg
  echo "=== MUSE_A_FXS=$1 MUSE_LV8_VAR=$2" >> tests67.txt
  docker exec -e MUSE_A_FXS=$1 -e MUSE_LV8_VAR=$2 okc bash -lc "cd /work && timeout 2400 python3 /work/muse_decode_layer/dev/run_judge.py /work/muse_decode_layer $F --no-bench" > t67_$1_$2.log 2>&1
  grep -E "^test (PASS|FAIL)|FAILED|Error" t67_$1_$2.log | cut -c1-220 >> tests67.txt
done
echo TESTSDONE >> tests67.txt
for cfg in "0 3" "1 67" "2 67" "0 3" "2 67"; do set -- $cfg
  echo "=== MUSE_A_FXS=$1 MUSE_LV8_VAR=$2" >> bench67.txt
  docker exec -e MUSE_A_FXS=$1 -e MUSE_LV8_VAR=$2 okc bash -lc "cd /work && timeout 2400 python3 /work/muse_decode_layer/dev/run_judge.py /work/muse_decode_layer $F --no-tests --check-graph --only 'ctx=80000 layer=sliding' --reps 60" >> bench67.txt 2>&1
done
echo ALLDONE >> bench67.txt
