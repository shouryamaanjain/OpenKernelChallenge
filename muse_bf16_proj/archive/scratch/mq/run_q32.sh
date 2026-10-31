#!/bin/bash
cd /work/muse_bf16_proj/scratch/mq
export MQ_SRC=${MQ_SRC:-mq_v12.cu}
export MQ_LIST_DEF='X(4,2,4,2,4,1,256,3) X(4,2,4,2,4,1,320,3) X(4,2,4,4,4,1,256,3) X(4,2,8,2,8,1,256,3) X(4,2,4,2,4,1,256,1) X(2,2,4,2,4,1,256,3) X(2,2,4,2,4,1,320,3) X(4,1,8,2,8,1,320,1)'
python mqtest.py qkv_gate 32 4,2,4,2,4,1,320,3 4,2,4,2,4,1,256,3 4,2,4,4,4,1,256,3 4,2,8,2,8,1,256,3
python mqtest.py qkv_gate 16 2,2,4,2,4,1,320,3 2,2,4,2,4,1,256,3
python mqtest.py pooler 32 4,1,8,2,8,1,320,1
