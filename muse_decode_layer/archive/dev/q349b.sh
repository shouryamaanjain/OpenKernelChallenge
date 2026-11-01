#!/bin/bash
cd /work/muse_decode_layer
until grep -q DONE dev/q349_kprof.log 2>/dev/null; do sleep 10; done
python3 dev/kprof.py sub_v349k.py 8,10 12 2>&1 | grep -E "^==|bnd7|lfin|moe_fused|^ +[0-9]+ start" | cut -c1-120 > dev/q349b_kprof.log
echo DONE >> dev/q349b_kprof.log
