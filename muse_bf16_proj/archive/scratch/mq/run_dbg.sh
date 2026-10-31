#!/bin/bash
cd /work/muse_bf16_proj
export MQ_SRC=mq_v6.cu MQ_REPS=3
export MQ_LIST_DEF='X(4,2,4,2,3,1,256,1) X(4,2,4,2,5,1,256,1) X(4,2,4,2,4,1,256,1)'
timeout 900 compute-sanitizer --print-limit 5 python scratch/mq/mqtest.py o 32 4,2,4,2,3,1,256,1 4,2,4,2,5,1,256,1 2>&1 | grep -v CUDAEvent | tail -15
timeout 900 compute-sanitizer --tool racecheck --print-limit 5 python scratch/mq/mqtest.py o 32 4,2,4,2,3,1,256,1 2>&1 | grep -v CUDAEvent | tail -15
