#!/bin/bash
# one lock hold: timelines + timing + correctness of the batched sorter (v465)
cd /work/muse_attention_decode
for a in "3 HS_FAST=True HS_HSU=8" "5 HS_BIG=True HS_FAST=True HS_HSU=8" "5 HS_BIG=True HS_FAST=True HS_HSU=12"; do
  echo "== timeline case $a"; timeout 300 python scratch/tl465/run_rel2.py scratch/tl465/sub_tl465.py ${a%% *} scratch/tl465/names.json ${a#* } 2>&1 | tail -7
done
timeout 900 python scratch/abknob.py 3,5 sub_v465.py 'sub_v465.py:HS_FAST=True|HS_HSU=8' 'sub_v465.py:HS_FAST=True|HS_HSU=4' 'sub_v465.py:HS_BIG=True|HS_FAST=True' 'sub_v465.py:HS_BIG=True|HS_FAST=True|HS_HSU=12' 'sub_v465.py:HS_BIG=True|HS_FAST=True|HS_HSU=8' sub_v465.py 2>&1 | tail -16
cd scratch && timeout 600 python benchcheck.py /work/muse_attention_decode/scratch/win/t_fast8.py 3,5 2>&1 | cut -c1-40
