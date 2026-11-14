#!/bin/bash
# CPU-only nvcc builds (no GPU touched) of the full and route-row builds for the snapshot and each proposed diff.
cd /work/serving/research/b26/compile
FL="-Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/tmp-L2/python/sglang/kernels/jit/include"
declare -A EXTRA=([route_rows]="-DMAXM_N=8192 -DROW_SLOTS_N=1" [full]="-DMAXM_N=1024")
for v in base d1_pack_with_consumers d2_pack_in_blocks d3_prefetch_row_token; do
  for b in full route_rows; do
    ( CUDA_VISIBLE_DEVICES= /usr/local/cuda/bin/nvcc $FL ${EXTRA[$b]} -c $v/cuda_$b.cu -o $v/$b.o > $v/$b.log 2>&1; echo "$v $b rc=$?" ) &
  done
done
wait
