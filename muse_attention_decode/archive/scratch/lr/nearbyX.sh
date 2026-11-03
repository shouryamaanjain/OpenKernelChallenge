#!/bin/bash
# targeted nearby-shape correctness for the FB (decode) / DC + LR + SP (verify) instances of one implementation
f=$1
cd /work/muse_attention_decode/scratch
run() { r=$(timeout 300 python benchcheck.py /work/muse_attention_decode/$f "$@" 2>&1 | grep -E "PASS|FAIL|Error|error" | cut -c1-8 | tr '\n' ' '); echo "$* -> $r"; }
for ov in "batch=24" "batch=48" "ctx=20000" "ctx=120000" "spread=mixed" "dist=edges" "batch=8" "batch=2 ctx=100000"; do run 3,5 $ov; done
for ov in "ctx=20000" "ctx=50000" "ctx=95000" "ctx=130000" "dist=edges" "seed=21"; do run 1,7 $ov; done
for ov in "batch=12" "batch=20" "batch=24" "batch=40" "ctx=2047" "ctx=2050" "ctx=500" "dist=edges" "spread=mixed"; do run 2,4,8,10 $ov; done
