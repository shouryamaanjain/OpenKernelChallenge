#!/bin/bash
cd /work/muse_bf16_proj/scratch/mq
export MQ_SRC=mq_v8.cu
export MQ_LIST_DEF='X(4,2,6,2,4,1,256,1) X(4,2,6,2,4,1,0,1) X(4,2,6,2,6,1,256,1) X(4,2,4,2,6,1,256,1)'
for c in 4,2,6,2,4,1,0,1 4,2,6,2,4,1,256,1 4,2,6,2,6,1,256,1 4,2,4,2,6,1,256,1; do
  timeout 300 python crash8.py unpooler 32 $c 300 2>&1 | grep -E "ok|rror" | head -2
done
