#!/bin/bash
cd /work/muse_bf16_proj/scratch/mq
export MQ_SRC=mq_v12.cu
export MQ_LIST_DEF='X(4,1,8,2,8,1,768,1) X(4,1,12,2,12,1,768,1) X(2,1,8,2,8,1,768,1) X(1,1,8,2,8,1,768,1) X(4,1,8,4,4,1,768,1) X(4,1,4,2,4,1,256,1)'
python mq18test.py 32 4,1,8,2,8,1,768,1 4,1,12,2,12,1,768,1 4,1,8,4,4,1,768,1
python mq18test.py 16 2,1,8,2,8,1,768,1
python mq18test.py 8 1,1,8,2,8,1,768,1
python mq18test.py 1 1,1,8,2,8,1,768,1
