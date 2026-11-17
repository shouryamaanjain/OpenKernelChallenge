#!/usr/bin/env bash
# Timing runs of the dense-projection kernels (wt-proj), all under one hold of the GPU lock.
E="docker exec -e PYTHONPATH=/work/serving/wt-proj/python okc-serve python /work/serving/rig/bench/proj_kernels.py"
for w in "qkv 8" "qkv 16" "qkv 24,32" "o 8" "o 16" "o 24,32" "router8 2,8" "router 16" "router 24,32"; do
  set -- $w
  $E sweep $1 $2 2>&1 | grep -v USDT
done
