#!/bin/bash
# Usage (inside okc-serve): run_ptxas.sh <kernel .cuh> <out dir> <variant: route_rows|full>; layout dump + ptxas -v.
set -e
K=$1; OUT=$2; v=$3; mkdir -p $OUT
SNAPI=/work/serving/snap-X13/python/sglang/kernels/jit/include
TVMI=/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include
D=/work/serving/research/b77/wpath/smem
case $v in
  route_rows) F="-DROW_SLOTS_N=1 -DMAXM_N=20480";;
  full) F="-DMAXM_N=1024";;
esac
nice -n 19 nvcc -std=c++20 -gencode arch=compute_90a,code=sm_90a -w -Xptxas -v -I$(dirname $K) -I$SNAPI -I$TVMI \
  -DKFILE="\"$K\"" -DSCRATCH_PAIRS_N=20480 -DSGL_CUDA_ARCH=900 --use_fast_math -DFORCE_KERNEL $F \
  -cubin -o $OUT/k_$v.cubin $D/dump_layout.cu 2>&1 | grep -i "moe_kernel\|registers\|spill\|smem" | grep -A3 moe_kernel | head -8
nice -n 19 nvcc -std=c++20 -gencode arch=compute_90a,code=sm_90a -w -I$(dirname $K) -I$SNAPI -I$TVMI \
  -DKFILE="\"$K\"" -DSCRATCH_PAIRS_N=20480 -DSGL_CUDA_ARCH=900 --use_fast_math $F -o $OUT/dump_$v $D/dump_layout.cu -lcuda
echo "== $v"; $OUT/dump_$v
