#!/bin/bash
cd /work/muse_bf16_proj
export MQ_SRC=mq_v11d.cu
export MQ_LIST_DEF='X(4,2,4,2,4,1,264,1) X(4,2,4,2,4,1,8,1) X(4,2,4,2,4,1,9,1) X(4,2,4,2,4,1,10,1) X(4,2,4,2,4,1,11,1) X(4,2,4,2,4,1,1032,1) X(4,2,4,2,4,1,265,1)'
echo "unpooler consumer-only variants: esc / noesc / noesc+nomma / noesc+nox / noesc+nox+nomma / ring only / esc+nomma"
python scratch/mq/mqtest.py unpooler 32 4,2,4,2,4,1,264,1 4,2,4,2,4,1,8,1 4,2,4,2,4,1,9,1 4,2,4,2,4,1,10,1 4,2,4,2,4,1,11,1 4,2,4,2,4,1,1032,1 4,2,4,2,4,1,265,1 2>&1 | grep -E " t =" | grep -v cublas
