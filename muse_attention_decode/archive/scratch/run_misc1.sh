#!/bin/bash
cd /work/muse_attention_decode
echo "== ptload microbench"
python scratch/ptload/ptl.py 2>&1 | grep -E "n=|DONE|rror"
echo "== sort on/off calibration (v238)"
python scratch/abknob.py 3,5 sub_v238.py "sub_v238.py:SORT_L1=False" 2>&1 | tail -6
