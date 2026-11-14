#!/bin/bash
# CPU-only nvcc builds (no GPU touched) of the A-only builds for wt-b and D2.
cd /work/serving/research/b28/compile
FL="-Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/wt-b/python/sglang/kernels/jit/include"
declare -A EXTRA=([rows8]="-DMAXM_N=1024 -DA_PATH_ONLY -DEARLYARR" [rows32]="-DMAXM_N=1024 -DA_PATH_ONLY -DMPASS -DEARLYARR")
for v in base d2; do for b in rows8 rows32; do
  ( CUDA_VISIBLE_DEVICES= /usr/local/cuda/bin/nvcc $FL ${EXTRA[$b]} -c $v/cuda_$b.cu -o $v/$b.o > $v/$b.log 2>&1; echo "$v $b rc=$?" ) &
done; done; wait
