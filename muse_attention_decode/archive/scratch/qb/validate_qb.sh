#!/bin/bash
# usage (inside the container, from /work/muse_attention_decode/scratch): bash qb/validate_qb.sh impl.py
f=$1
timeout 900 flock /work/.gpu.lock python benchcheck.py $f 9,11 2>&1 | sed -E "s/\{[^}]*\}//" | cut -c1-60
for ov in "ctx=60000" "spread=mixed ctx=20000" "spread=mixed ctx=60000" "ctx=5000" "page=64" "kv_scale=0.015625 ctx=30000"; do
  timeout 900 flock /work/.gpu.lock python benchcheck.py $f 9,11 $ov 2>&1 | sed -E "s/\{[^}]*\}//" | cut -c1-40 | sed "s/^/$ov: /"
done
for c in 9 11; do timeout 900 flock /work/.gpu.lock python stress.py $f $c 300 2>&1 | grep -E "FAIL|done|Error" | tail -2; done
