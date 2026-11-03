#!/bin/bash
# nearby-shape correctness for verify full (BALQ on batch 16 / 32: attn8bq) of one implementation
f=$1
cd /work/muse_attention_decode/scratch
run() { r=$(timeout 300 python benchcheck.py /work/muse_attention_decode/$f "$@" 2>&1 | grep -E "PASS|FAIL|Error|error" | cut -c1-8 | tr '\n' ' '); echo "$* -> $r"; }
for ov in "batch=12" "batch=20" "batch=24" "batch=28" "batch=40" "batch=8" "ctx=20000" "ctx=60000" "ctx=120000" "spread=mixed" "spread=fixed" "dist=edges" "dist=normal" "seed=17" "page=64" "heads=dp ctx=20000"; do run 9,11 $ov; done
