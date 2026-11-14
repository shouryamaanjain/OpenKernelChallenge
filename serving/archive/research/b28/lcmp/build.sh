#!/bin/bash
# CPU-only nvcc builds (no GPU touched, niced) of snap-L1 and snap-L2, all four builds, to compare device code.
cd /work/serving/research/b28/lcmp
FL="-Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include"
for v in L1 L2; do
  INC="-I/work/serving/snap-$v/python/sglang/kernels/jit/include"
  RS="-DROW_SLOTS_N=1"; [ $v = L1 ] && RS="-DTOPK_N=1"
  declare -A EXTRA=([routes]="-DMAXM_N=8192 $RS" [full]="-DMAXM_N=1024" [rows8]="-DMAXM_N=1024 -DA_PATH_ONLY -DEARLYARR" [rows32]="-DMAXM_N=1024 -DA_PATH_ONLY -DMPASS -DEARLYARR")
  for b in rows8 rows32 full routes; do
    ( CUDA_VISIBLE_DEVICES= nice -n 19 /usr/local/cuda/bin/nvcc $FL $INC ${EXTRA[$b]} -c $v/cuda_$b.cu -o $v/$b.o > $v/$b.log 2>&1; echo "$v $b rc=$?" ) &
  done
  wait
done
