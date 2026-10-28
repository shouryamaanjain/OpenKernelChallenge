#!/bin/bash
cd /work/muse_attention_decode/scratch/tl
while ! grep -q "^DONE" /work/muse_attention_decode/scratch/out_v269.txt 2>/dev/null; do sleep 5; done
timeout 900 flock /work/.gpu.lock python tl_clk.py sub_v268tls.py 3,5 names_l1sort268.json 2>&1 | grep -v Warn | grep -E "case|start|rows|idx|gathers|count|scatter|tile0|loop end|global"
echo DONE
