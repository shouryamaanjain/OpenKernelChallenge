#!/bin/bash
# CPU-only compile of the three variants (no GPU is touched: nvcc only); run inside the judge-image container.
set -u
cd /work/serving/research/b22/compile
FL="-Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/wt-b/python/sglang/kernels/jit/include"
for v in base noc7 all; do
  ( CUDA_VISIBLE_DEVICES= /usr/local/cuda/bin/nvcc $FL -DMAXM_N=1024 -c $v/cuda_full.cu -o $v/full.o > $v/full.log 2>&1; echo "$v full rc=$?" ) &
  ( CUDA_VISIBLE_DEVICES= /usr/local/cuda/bin/nvcc $FL -DTOPK_N=1 -DMAXM_N=8192 -c $v/cuda_rows.cu -o $v/rows.o > $v/rows.log 2>&1; echo "$v rows rc=$?" ) &
done
wait
