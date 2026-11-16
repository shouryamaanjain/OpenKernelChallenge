#!/bin/bash
# Usage (inside okc-serve): run_dump.sh <kernel .cuh path> <out dir>; builds the layout dump for the four variants.
set -e
K=$1; OUT=$2; mkdir -p $OUT
SNAPI=/work/serving/snap-X13/python/sglang/kernels/jit/include
TVMI=/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include
D=/work/serving/research/b77/wpath/smem
for v in route_rows full rows32 rows8; do
  case $v in
    route_rows) F="-DROW_SLOTS_N=1 -DMAXM_N=20480";;
    full) F="-DMAXM_N=1024";;
    rows32) F="-DMAXM_N=1024 -DA_PATH_ONLY -DMPASS -DEARLYARR";;
    rows8) F="-DMAXM_N=1024 -DA_PATH_ONLY -DEARLYARR";;
  esac
  nice -n 19 nvcc -std=c++20 -gencode arch=compute_90a,code=sm_90a -w -I$(dirname $K) -I$SNAPI -I$TVMI -DKFILE="\"$K\"" -DSCRATCH_PAIRS_N=20480 -DSGL_CUDA_ARCH=900 --use_fast_math $F \
    -o $OUT/dump_$v $D/dump_layout.cu -lcuda
  echo "== $v"; $OUT/dump_$v
done
