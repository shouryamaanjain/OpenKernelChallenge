#!/bin/bash
cd /work/muse_attention_decode
timeout 900 python scratch/abknob.py 7,7 "sub_v256.py" "sub_v256.py:HEADF_K=33|HEADF_C=2" "sub_v256.py:HEADF_K=16|HEADF_C=4" "sub_v256.py:HEADF_K=20|HEADF_C=3" 2>&1 | tail -20
echo DONE
