#!/usr/bin/env bash
# Router-logits sweep + before/after table (wt-proj), under one hold of the GPU lock.
E="docker exec -e PYTHONPATH=/work/serving/wt-proj/python okc-serve python /work/serving/rig/bench"
$E/proj_kernels.py sweep 2,8,16,24,32 2>&1 | grep -v USDT
$E/proj_kernels.py time 1,2,4,8,16,24,32,64 2>&1 | grep -v USDT
