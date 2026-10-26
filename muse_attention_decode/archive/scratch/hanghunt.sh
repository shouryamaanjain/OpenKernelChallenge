#!/bin/bash
# usage: hanghunt.sh <file.py> <fresh-process reps> <cases for stress>
f=$1; n=$2; cases=$3
cd /work/muse_attention_decode/scratch
for c in $cases; do
  timeout 300 python stress.py /work/muse_attention_decode/$f $c 3000 2>&1 | tail -1 | sed "s/^/stress $c: /"; echo "  rc=${PIPESTATUS[0]}"
done
for i in $(seq 1 $n); do
  timeout 150 python benchcheck.py /work/muse_attention_decode/$f 6,8 2>&1 | awk '{print $1, $2}' | tr '\n' ' '; echo " rc=${PIPESTATUS[0]}"
done
