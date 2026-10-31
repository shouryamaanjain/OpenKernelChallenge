#!/bin/bash
cd /work/muse_bf16_proj/scratch/mq
export MQ_LIST_DEF='X(4,1,8,2,8,1,256,1) X(4,1,8,2,8,1,320,1) X(4,2,4,2,4,1,256,1) X(4,2,4,2,4,1,320,1) X(2,2,4,2,4,1,256,1) X(2,2,4,2,4,1,320,1) X(4,2,4,2,4,1,256,3) X(2,2,4,2,4,1,256,3) X(1,1,8,2,8,1,256,1) X(1,1,8,2,8,1,320,1)'
for v in mq_v14.cu mq_v15.cu; do
  echo "== $v"
  MQ_SRC=$v python mqtest.py pooler 32 4,1,8,2,8,1,320,1 4,1,8,2,8,1,256,1
  MQ_SRC=$v python mqtest.py o 32 4,2,4,2,4,1,320,1 4,2,4,2,4,1,256,1
  MQ_SRC=$v python mqtest.py o 16 2,2,4,2,4,1,320,1 2,2,4,2,4,1,256,1
  MQ_SRC=$v python mqtest.py pooler 1 1,1,8,2,8,1,320,1 1,1,8,2,8,1,256,1
done
