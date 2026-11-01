#!/bin/bash
cd /work/muse_attention_decode/scratch
timeout 600 python benchcheck.py /work/muse_attention_decode/scratch/win/t_qs8.py 9,11 2>&1 | cut -c1-60
cd /work/muse_attention_decode
timeout 900 python scratch/abknob.py 9,11 sub_v468.py 'sub_v468.py:Q_SORT=True' 'sub_v468.py:Q_SORT=True|Q_SORT_HSU=24' sub_v468.py 2>&1 | tail -10
