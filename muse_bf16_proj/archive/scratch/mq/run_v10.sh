#!/bin/bash
cd /work/muse_bf16_proj
export MQ_LIST_DEF='X(4,2,4,2,4,1,256,1) X(4,1,12,2,12,1,256,1) X(4,1,8,2,8,1,256,1) X(2,2,4,2,4,1,256,1) X(2,1,8,2,8,1,256,1) X(4,2,4,2,4,1,320,1)'
for SRC in mq_v10.cu; do
  export MQ_SRC=$SRC; echo "=== $SRC"
  python scratch/mq/mqtest.py unpooler 32 4,2,4,2,4,1,256,1 4,2,4,2,4,1,320,1
  python scratch/mq/mqtest.py pooler 32 4,1,12,2,12,1,256,1 4,1,8,2,8,1,256,1
  python scratch/mq/mqtest.py unpooler 16 2,2,4,2,4,1,256,1
  python scratch/mq/mqtest.py pooler 16 2,1,8,2,8,1,256,1
  python scratch/mq/mqtest.py o 32 4,2,4,2,4,1,256,1
done
