#!/bin/bash
cd /work/serving/research/b26/compile
FL="-Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/tmp-L2/python/sglang/kernels/jit/include"
v=d2_pack_in_blocks
( CUDA_VISIBLE_DEVICES= /usr/local/cuda/bin/nvcc $FL -DMAXM_N=1024 -c $v/cuda_full.cu -o $v/full.o > $v/full.log 2>&1; echo "$v full rc=$?" ) &
( CUDA_VISIBLE_DEVICES= /usr/local/cuda/bin/nvcc $FL -DMAXM_N=8192 -DROW_SLOTS_N=1 -c $v/cuda_route_rows.cu -o $v/route_rows.o > $v/route_rows.log 2>&1; echo "$v route_rows rc=$?" ) &
wait
