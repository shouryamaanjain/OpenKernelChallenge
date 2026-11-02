#!/bin/bash
# nearby-config correctness for the decode16/32 sliding paths (cases 2, 4) of one implementation
f=$1
cd /work/muse_attention_decode/scratch
for c in 2 4; do
for ov in "ctx=3000" "ctx=2100" "ctx=1500" "ctx=40000" "ctx=120000" "spread=mixed" "spread=fixed" "seed=7" "seed=11" "dist=edges" "dist=normal" "page=64" "ctx=200" ; do
  r=$(timeout 300 python benchcheck.py /work/muse_attention_decode/$f $c $ov 2>&1 | grep -E "PASS|FAIL|Error|error" | head -1 | cut -c1-8)
  echo "case $c $ov -> $r"
done
done
for ov in "batch=24" "batch=12" "batch=48" "batch=20 spread=mixed"; do
  r=$(timeout 300 python benchcheck.py /work/muse_attention_decode/$f 2 $ov 2>&1 | grep -E "PASS|FAIL|Error|error" | head -1 | cut -c1-8)
  echo "case 2 $ov -> $r"
done
