#!/bin/bash
cd /work/muse_attention_decode
timeout 900 python scratch/abknob.py 3,5 sub_v465.py 'sub_v465.py:HS_FAST=True|HS_HSU=8' 'sub_v465.py:HS_FAST=True' 'sub_v465.py:HS_BIG=True|HS_FAST=True' 'sub_v465.py:HS_BIG=True|HS_FAST=True|HS_HSU=12' 'sub_v465.py:HS_BIG=True|HS_FAST=True|HS_HSU=8' sub_v465.py 2>&1 | tail -16
cd scratch && timeout 600 python benchcheck.py /work/muse_attention_decode/scratch/win/t_fast8.py 3,5 2>&1 | cut -c1-40
