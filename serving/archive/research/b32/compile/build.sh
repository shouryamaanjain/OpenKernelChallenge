#!/bin/bash
# CPU-only nvcc builds (CUDA_VISIBLE_DEVICES empty, nice 19) of wt-b + timeline.diff: without the flag (nf: all four
# builds, to compare with wt-b's SASS) and the route-row build with -DTEST_TIMELINE (tl). okc-serve only.
cd /work/serving/research/b32/compile
FL="-Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math -Xptxas -v -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/wt-b/python/sglang/kernels/jit/include"
declare -A EXTRA=([route_rows]="-DMAXM_N=8192 -DROW_SLOTS_N=1" [full]="-DMAXM_N=1024" [rows8]="-DMAXM_N=1024 -DA_PATH_ONLY -DEARLYARR" [rows32]="-DMAXM_N=1024 -DA_PATH_ONLY -DMPASS -DEARLYARR")
build() {  # dir build extra
  CUDA_VISIBLE_DEVICES= nice -n 19 /usr/local/cuda/bin/nvcc $FL ${EXTRA[$2]} $3 -c $1/cuda_$2.cu -o $1/$2.o > $1/$2.log 2>&1
  echo "$1 $2 rc=$?"
}
build c1 route_rows & build c1 full & build c1 rows8 & build c1 rows32 & build c1tl route_rows -DTEST_TIMELINE &
wait
