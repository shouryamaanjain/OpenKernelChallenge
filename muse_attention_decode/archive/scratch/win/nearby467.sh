#!/bin/bash
# nearby-config correctness for the decode-full sort paths (and a few others) of one implementation
f=$1
cd /work/muse_attention_decode/scratch
for ov in "batch=32" "batch=24" "batch=48" "batch=40 ctx=60000" "batch=32 ctx=20000" "batch=32 ctx=100000" "batch=32 ctx=120000" \
          "batch=32 spread=fixed" "batch=32 spread=mixed" "batch=16 spread=mixed" "batch=8" "batch=12 ctx=120000" "batch=16 ctx=40000" \
          "batch=32 page=64" "batch=16 page=64" "batch=32 heads=dp ctx=20000" "batch=4 ctx=120000" "batch=2 ctx=100000" "batch=64 ctx=30000" \
          "batch=32 dist=normal" "batch=32 dist=edges" "batch=32 seed=7" "batch=16 seed=9" "batch=28 ctx=90000"; do
  r=$(timeout 300 python benchcheck.py /work/muse_attention_decode/$f 5 $ov 2>&1 | grep -E "PASS|FAIL|Error|error" | head -1 | cut -c1-8)
  echo "$ov -> $r"
done
for ov in "batch=16 ctx=60000" "batch=32 ctx=100000" "batch=24 spread=mixed"; do
  r=$(timeout 300 python benchcheck.py /work/muse_attention_decode/$f 9,11 $ov 2>&1 | grep -E "PASS|FAIL|Error|error" | cut -c1-8 | tr '\n' ' ')
  echo "verify $ov -> $r"
done
