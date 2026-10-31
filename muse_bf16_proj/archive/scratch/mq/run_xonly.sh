#!/bin/bash
cd /work/muse_bf16_proj
export MQ_SRC=mq_v11.cu
export MQ_LIST_DEF='X(4,1,8,2,8,1,264,1) X(4,1,8,8,3,1,264,1) X(4,1,8,4,4,1,264,1) X(4,2,4,2,4,1,264,1) X(4,2,4,8,2,1,264,1) X(4,1,8,2,8,1,265,1) X(4,1,8,8,3,1,265,1)'
python scratch/mq/mqtest.py pooler 32 4,1,8,2,8,1,264,1 4,1,8,8,3,1,264,1 4,1,8,4,4,1,264,1 4,1,8,2,8,1,265,1 4,1,8,8,3,1,265,1 2>&1 | grep -E "t ="
python scratch/mq/mqtest.py unpooler 32 4,2,4,2,4,1,264,1 4,2,4,8,2,1,264,1 2>&1 | grep -E "t ="
