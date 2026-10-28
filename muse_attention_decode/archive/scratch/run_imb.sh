#!/bin/bash
cd /work/muse_attention_decode
python scratch/tl/tl_imb.py scratch/tl/sub_v238tl8q_sm.py 9 8 2>&1 | grep -vE "^\s*$" | tail -22
python scratch/tl/tl_imb.py scratch/tl/sub_v238tl1_sm.py 5 4 2>&1 | grep -vE "^\s*$" | tail -22
