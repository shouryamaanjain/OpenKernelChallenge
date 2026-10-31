#!/bin/bash
cd /work/muse_bf16_proj/scratch/mq
export MQ_SRC=${MQ_SRC:-mq_v13.cu}
export MQ_LIST_DEF='X(4,2,4,2,4,1,256,3) X(4,2,4,2,4,1,320,3) X(4,2,4,2,4,1,336,3) X(4,2,4,2,4,1,328,3)'
python mqtest.py qkv_gate 32 4,2,4,2,4,1,320,3 4,2,4,2,4,1,336,3 4,2,4,2,4,1,328,3 4,2,4,2,4,1,256,3
