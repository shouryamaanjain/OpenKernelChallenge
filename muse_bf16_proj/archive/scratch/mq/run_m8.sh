#!/bin/bash
cd /work/muse_bf16_proj
export MQ_SRC=mq_v11.cu
export MQ_LIST_DEF='X(1,2,4,2,4,1,256,1) X(1,1,8,2,8,1,256,1) X(1,2,4,4,4,1,256,1) X(1,1,4,4,4,1,256,1) X(1,1,8,8,3,1,256,1)'
python scratch/mq/mqtest.py o 8 1,2,4,2,4,1,256,1 1,2,4,4,4,1,256,1
python scratch/mq/mqtest.py pooler 8 1,1,8,2,8,1,256,1 1,1,4,4,4,1,256,1 1,1,8,8,3,1,256,1
python scratch/mq/mqtest.py o 1 1,2,4,2,4,1,256,1
python scratch/mq/mqtest.py pooler 1 1,1,8,2,8,1,256,1
