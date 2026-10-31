#!/bin/bash
cd /work/muse_bf16_proj
export MQ_SRC=mq_v8.cu MQ_REPS=2
export MQ_LIST_DEF='X(4,2,6,2,4,1,256,1) X(4,2,6,2,4,1,0,1) X(4,2,6,2,6,1,256,1) X(4,2,4,2,6,1,256,1)'
for c in 4,2,6,2,4,1,0,1 4,2,6,2,6,1,256,1 4,2,4,2,6,1,256,1 4,2,6,2,4,1,256,1; do
  echo "== $c"
  CUDA_LAUNCH_BLOCKING=1 timeout 600 compute-sanitizer --print-limit 3 python scratch/mq/mqtest.py unpooler 32 $c 2>&1 | grep -v CUDAEvent | grep -E "ERROR|Invalid|error|elements|t =|at |by thread" | head -12
done
