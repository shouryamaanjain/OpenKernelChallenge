#!/bin/bash
# nearby-config correctness for the batch-1 paths touched by the TLB warm-ups: d1s (0), d1f (1), v1s (6), v1f (7)
f=$1
cd /work/muse_attention_decode/scratch
for c in 0 1 6 7; do
for ov in "ctx=1000" "ctx=2047" "ctx=2049" "ctx=3000" "ctx=20000" "ctx=100000" "ctx=130000" "dist=edges" "dist=normal" "seed=17" "page=64" "kv_scale=0.015625" "heads=dp ctx=20000" "batch=2"; do
  r=$(timeout 300 python benchcheck.py /work/muse_attention_decode/$f $c $ov 2>&1 | grep -E "PASS|FAIL|Error|error" | head -1 | cut -c1-8)
  echo "case $c $ov -> $r"
done
done
