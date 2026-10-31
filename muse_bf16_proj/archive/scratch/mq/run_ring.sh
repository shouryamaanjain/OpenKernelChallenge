#!/bin/bash
cd /work/muse_bf16_proj
export MQ_SRC=mq_v11d.cu
export MQ_LIST_DEF='X(4,1,8,2,8,1,1024,1) X(4,1,8,8,3,1,1024,1) X(4,1,8,2,8,1,1032,1) X(4,1,8,8,3,1,1032,1) X(4,1,8,2,8,1,1026,1) X(4,1,8,8,3,1,1026,1) X(4,2,4,2,4,1,1024,1) X(4,2,4,2,4,1,1032,1) X(4,2,4,2,4,1,1026,1)'
echo "pooler: ring W+x / x only / W only"
python scratch/mq/mqtest.py pooler 32 4,1,8,2,8,1,1024,1 4,1,8,8,3,1,1024,1 4,1,8,2,8,1,1032,1 4,1,8,8,3,1,1032,1 4,1,8,2,8,1,1026,1 4,1,8,8,3,1,1026,1 2>&1 | grep -E " t ="
echo "unpooler: ring W+x / x only / W only"
python scratch/mq/mqtest.py unpooler 32 4,2,4,2,4,1,1024,1 4,2,4,2,4,1,1032,1 4,2,4,2,4,1,1026,1 2>&1 | grep -E " t ="
