#!/bin/bash
cd /work/muse_bf16_proj/scratch/mq
export MQ_LIST_DEF='X(4,2,4,2,4,1,256,3) X(4,2,4,2,4,1,320,3) X(2,2,4,2,4,1,256,3) X(2,2,4,2,4,1,320,3) X(4,3,4,2,4,1,256,4) X(4,1,8,2,8,1,256,1)'
for v in mq_v13.cu mq_v14.cu; do
  echo "== $v"
  MQ_SRC=$v python mqtest.py qkv_gate 32 4,2,4,2,4,1,320,3 4,2,4,2,4,1,256,3 4,3,4,2,4,1,256,4
  MQ_SRC=$v python mqtest.py qkv_gate 16 2,2,4,2,4,1,320,3 2,2,4,2,4,1,256,3
done
MQ_SRC=mq_v14.cu python mqtest.py pooler 32 4,1,8,2,8,1,256,1
