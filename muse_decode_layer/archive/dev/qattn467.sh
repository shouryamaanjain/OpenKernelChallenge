#!/bin/bash
cd /work
python3 harness/run.py /work/muse_attention_decode /work/muse_attention_decode/sub_v467.py --no-tests --sub-only --reps 30 2>&1 | grep -vE "^\s*$" | cut -c1-200 > /work/muse_decode_layer/dev/qattn467.log
echo DONE >> /work/muse_decode_layer/dev/qattn467.log
