#!/bin/bash
# CPU-only compile of the four expert-kernel builds from wt-b (nvcc only, no GPU touched); run inside okc-serve.
cd /work/serving/rig/tmp_compile
FL="-Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/wt-b/python/sglang/kernels/jit/include"
( CUDA_VISIBLE_DEVICES= /usr/local/cuda/bin/nvcc $FL -DMAXM_N=8192 -DTOPK_N=1 -c cuda_rows.cu -o rows.o > rows.log 2>&1; echo "rows rc=$?" ) &
( CUDA_VISIBLE_DEVICES= /usr/local/cuda/bin/nvcc $FL -DMAXM_N=1024 -c cuda_full.cu -o full.o > full.log 2>&1; echo "full rc=$?" ) &
( CUDA_VISIBLE_DEVICES= /usr/local/cuda/bin/nvcc $FL -DMAXM_N=1024 -DA_PATH_ONLY -DEARLYARR -c cuda_rows8.cu -o rows8.o > rows8.log 2>&1; echo "rows8 rc=$?" ) &
( CUDA_VISIBLE_DEVICES= /usr/local/cuda/bin/nvcc $FL -DMAXM_N=1024 -DA_PATH_ONLY -DMPASS -DEARLYARR -c cuda_rows32.cu -o rows32.o > rows32.log 2>&1; echo "rows32 rc=$?" ) &
wait
grep -h "error\|warning" *.log | head -10
