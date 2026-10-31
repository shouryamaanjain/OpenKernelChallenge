#!/bin/bash
cd /work/muse_bf16_proj
export MQ_SRC=mq_v8.cu
export MQ_LIST_DEF='X(4,2,4,2,4,1,256,1) X(4,2,4,2,4,1,0,1) X(4,1,12,2,6,1,256,1) X(4,2,4,2,4,1,256,3) X(2,2,4,2,4,1,256,1) X(4,2,4,2,5,1,256,1) X(4,2,4,2,4,1,320,1) X(4,2,6,2,4,1,256,1) X(4,2,4,2,6,1,256,1)'
python scratch/mq/mqtest.py unpooler 32 4,2,4,2,4,1,256,1 4,2,4,2,4,1,0,1 4,2,4,2,4,1,320,1 4,2,6,2,4,1,256,1 4,2,4,2,6,1,256,1
python scratch/mq/mqtest.py pooler 32 4,1,12,2,6,1,256,1
python scratch/mq/mqtest.py qkv_gate 32 4,2,4,2,4,1,256,3
python scratch/mq/mqtest.py o 32 4,2,4,2,5,1,256,1
python scratch/mq/mqtest.py unpooler 16 2,2,4,2,4,1,256,1
