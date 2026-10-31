#!/bin/bash
cd /work/muse_bf16_proj/scratch/mq
export MQ_SRC=mq_v9.cu
export MQ_LIST_DEF='X(4,2,6,2,6,1,256,1) X(4,2,6,2,6,1,0,1) X(4,2,4,2,4,1,256,1) X(4,2,4,2,6,1,256,1) X(4,1,12,2,6,1,256,1) X(4,2,4,2,4,1,256,3) X(2,2,4,2,4,1,256,1) X(2,1,12,2,6,1,256,1) X(2,2,4,2,4,1,256,3) X(4,2,4,2,4,1,256,2) X(4,2,4,2,2,1,256,1) X(4,2,4,4,4,1,256,1)'
echo "== crash repro (300 eager runs each)"
for c in 4,2,6,2,6,1,0,1 4,2,6,2,6,1,256,1 4,2,4,2,2,1,256,1 4,1,12,2,6,1,256,1; do timeout 300 python crash8.py unpooler 32 $c 300 2>&1 | grep -E "ok|rror" | head -1; done
cd /work/muse_bf16_proj
echo "== timing"
python scratch/mq/mqtest.py unpooler 32 4,2,4,2,4,1,256,1 4,2,4,2,6,1,256,1 4,2,6,2,6,1,256,1 4,2,4,4,4,1,256,1 4,2,4,2,2,1,256,1
python scratch/mq/mqtest.py pooler 32 4,1,12,2,6,1,256,1 4,2,4,2,4,1,256,2
python scratch/mq/mqtest.py qkv_gate 32 4,2,4,2,4,1,256,3
python scratch/mq/mqtest.py unpooler 16 2,2,4,2,4,1,256,1
python scratch/mq/mqtest.py pooler 16 2,1,12,2,6,1,256,1
python scratch/mq/mqtest.py qkv_gate 16 2,2,4,2,4,1,256,3
