#!/bin/bash
# all 12 scored cases under broad overrides (one implementation)
f=$1
cd /work/muse_attention_decode/scratch
for ov in "page=64" "spread=mixed" "dist=edges" "kv_scale=0.015625" "ctx=100000" "ctx=150000" "dist=normal" "seed=31"; do
  r=$(timeout 900 python benchcheck.py /work/muse_attention_decode/$f 0,1,2,3,4,5,6,7,8,9,10,11 $ov 2>&1 | grep -oE "^[0-9]+ (PASS|FAIL)|Error[^:]*" | tr '\n' ' ')
  echo "$ov -> $r"
done
