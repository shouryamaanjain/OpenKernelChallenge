#!/bin/bash
# CPU-only nvcc builds (no GPU touched) of the four expert-kernel variants, for the snapshot and both splits.
cd /work/serving/research/b25/compile
FL="-Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/wt-b/python/sglang/kernels/jit/include"
declare -A EXTRA=([routes]="-DMAXM_N=8192 -DTOPK_N=1" [full]="-DMAXM_N=1024" [rows8]="-DMAXM_N=1024 -DA_PATH_ONLY -DEARLYARR" [rows32]="-DMAXM_N=1024 -DA_PATH_ONLY -DMPASS -DEARLYARR")
for v in base host host_ptx; do
  for b in rows8 rows32 full routes; do
    ( CUDA_VISIBLE_DEVICES= /usr/local/cuda/bin/nvcc $FL ${EXTRA[$b]} -MD -MF $v/$b.o.d -c $v/cuda_$b.cu -o $v/$b.o > $v/$b.log 2>&1; echo "$v $b rc=$?" ) &
  done
done
wait
