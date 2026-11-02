#!/bin/bash
# nearby-config correctness for the verify paths touched by attn8y (case 7) / attn8ys (cases 8, 10) + the decode-full suite
f=$1
cd /work/muse_attention_decode/scratch
bash /work/muse_attention_decode/scratch/win/nearby467.sh $f
for c in 8 10; do
for ov in "batch=12" "batch=20" "batch=24" "batch=28" "batch=40" "batch=48" "batch=64 ctx=30000" "ctx=2000" "ctx=2047" "ctx=2050" "ctx=500" \
          "spread=fixed" "spread=mixed" "dist=normal" "dist=edges" "seed=13" "page=64" "heads=dp ctx=20000"; do
  r=$(timeout 300 python benchcheck.py /work/muse_attention_decode/$f $c $ov 2>&1 | grep -E "PASS|FAIL|Error|error" | head -1 | cut -c1-8)
  echo "case $c $ov -> $r"
done
done
for ov in "ctx=20000" "ctx=50000" "ctx=95000" "ctx=130000" "spread=fixed" "spread=mixed" "dist=normal" "seed=21" "page=64" "heads=dp ctx=20000"; do
  r=$(timeout 300 python benchcheck.py /work/muse_attention_decode/$f 7 $ov 2>&1 | grep -E "PASS|FAIL|Error|error" | head -1 | cut -c1-8)
  echo "case 7 $ov -> $r"
done
