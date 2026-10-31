#!/bin/bash
cd /work/muse_bf16_proj
export MQ_SRC=mq_v11.cu MQ_REPS=3
export MQ_LIST_DEF='X(4,1,4,8,3,1,256,1) X(4,1,4,4,3,1,256,1) X(4,1,4,2,4,1,256,1) X(4,1,4,8,3,1,0,1)'
for c in 4,1,4,8,3,1,256,1 4,1,4,4,3,1,256,1 4,1,4,2,4,1,256,1 4,1,4,8,3,1,0,1; do
  python scratch/mq/mqtest.py pooler 32 $c 2>&1 | grep -E "off by|rror"
done
python scratch/mq/mqtest.py unpooler 32 4,1,4,8,3,1,256,1 2>&1 | grep -E "off by|rror"
