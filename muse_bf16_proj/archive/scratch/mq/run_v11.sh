#!/bin/bash
cd /work/muse_bf16_proj
export MQ_SRC=mq_v11.cu
export MQ_LIST_DEF='X(4,2,4,2,4,1,256,1) X(4,2,4,8,2,1,256,1) X(4,2,4,4,3,1,256,1) X(4,1,8,2,8,1,256,1) X(4,1,8,8,3,1,256,1) X(4,1,4,8,3,1,256,1) X(4,1,8,4,4,1,256,1) X(2,1,8,8,4,1,256,1) X(2,2,4,8,2,1,256,1)'
python scratch/mq/mqtest.py unpooler 32 4,2,4,2,4,1,256,1 4,2,4,8,2,1,256,1 4,2,4,4,3,1,256,1
python scratch/mq/mqtest.py pooler 32 4,1,8,2,8,1,256,1 4,1,8,8,3,1,256,1 4,1,4,8,3,1,256,1 4,1,8,4,4,1,256,1
python scratch/mq/mqtest.py pooler 16 2,1,8,8,4,1,256,1
python scratch/mq/mqtest.py unpooler 16 2,2,4,8,2,1,256,1
