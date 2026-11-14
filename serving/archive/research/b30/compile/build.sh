#!/bin/bash
# CPU-only nvcc builds (CUDA_VISIBLE_DEVICES empty, nice 19) of wt-b (base: A-only builds; its full and route-row
# builds are in research/b29/compile/base) and of wt-b + o1 (all four builds), with ptxas -v. okc-serve only.
cd /work/serving/research/b30/compile
FL="-Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math -Xptxas -v -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/wt-b/python/sglang/kernels/jit/include"
declare -A EXTRA=([route_rows]="-DMAXM_N=8192 -DROW_SLOTS_N=1" [full]="-DMAXM_N=1024" [rows8]="-DMAXM_N=1024 -DA_PATH_ONLY -DEARLYARR" [rows32]="-DMAXM_N=1024 -DA_PATH_ONLY -DMPASS -DEARLYARR")
build() {  # dir build
  CUDA_VISIBLE_DEVICES= nice -n 19 /usr/local/cuda/bin/nvcc $FL ${EXTRA[$2]} -c $1/cuda_$2.cu -o $1/$2.o > $1/$2.log 2>&1
  echo "$1 $2 rc=$?"
}
for V in ${V:-o2}; do
  build $V route_rows & build $V full & build $V rows8 & build $V rows32 &
done
wait
