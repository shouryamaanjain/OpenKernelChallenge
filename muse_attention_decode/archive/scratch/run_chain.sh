#!/bin/bash
# runs after v263a finishes
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_v263a.txt 2>/dev/null; do sleep 5; done
/work/muse_attention_decode/scratch/run_v263b.sh > /work/muse_attention_decode/scratch/out_v263b.txt 2>&1
/work/muse_attention_decode/scratch/run_v264t.sh > /work/muse_attention_decode/scratch/out_v264t.txt 2>&1
