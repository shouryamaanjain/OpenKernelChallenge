#!/bin/bash
cd /work/muse_attention_decode
python scratch/sweep/presort.py 3,5 sub_v238.py "sub_v238.py:SORT_L1=False" 2>&1 | grep -E "decode|DONE|rror"
python scratch/sweep/presort.py 9,11 sub_v238.py sub_v243.py 2>&1 | grep -E "verify|DONE|rror"
