#!/bin/bash
# CPU-only nvcc builds (GPU hidden, nice 19) of the four expert builds and the verify-attention build, from wt-b (A)
# and from wt-b + in_scope.diff (B, research/b35/applied). Flags as load_jit uses them (arch.py defaults; the expert
# op adds --use_fast_math and its -D flags; the attention op adds nothing). okc-serve only.
cd /work/serving/research/b35/compile
BASE="-Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/wt-b/python/sglang/kernels/jit/include"
declare -A EXTRA=([route_rows]="--use_fast_math -DMAXM_N=8192 -DROW_SLOTS_N=1" [full]="--use_fast_math -DMAXM_N=1024" [rows8]="--use_fast_math -DMAXM_N=1024 -DA_PATH_ONLY -DEARLYARR" [rows32]="--use_fast_math -DMAXM_N=1024 -DA_PATH_ONLY -DMPASS -DEARLYARR" [attention]="")
HDR='#include <tvm/ffi/container/tensor.h>\n#include <tvm/ffi/dtype.h>\n#include <tvm/ffi/error.h>\n#include <tvm/ffi/extra/c_env_api.h>\n#include <tvm/ffi/function.h>\n'
tu() {  # dir build tree
  local csrc=$3/python/sglang/kernels/jit/csrc/muse_spark
  if [[ $2 == attention ]]; then
    printf "$HDR#include \"$csrc/verify_attention.cuh\"\nnamespace sglang {\nTVM_FFI_DLL_EXPORT_TYPED_FUNC(forward, (muse_spark_verify_attention_forward));\nTVM_FFI_DLL_EXPORT_TYPED_FUNC(max_active_clusters, (muse_spark_verify_attention_max_active_clusters));\n}\n" > $1/cuda_$2.cu
  else
    local fn=muse_spark_nvfp4_experts_forward; [[ $2 == route_rows ]] && fn=muse_spark_nvfp4_experts_route_rows_forward
    printf "$HDR#include \"$csrc/nvfp4_experts_launch.cuh\"\nnamespace sglang {\nTVM_FFI_DLL_EXPORT_TYPED_FUNC(forward, ($fn));\n}\n" > $1/cuda_$2.cu
  fi
}
build() {  # dir build tree
  mkdir -p $1; tu $1 $2 $3
  CUDA_VISIBLE_DEVICES= nice -n 19 /usr/local/cuda/bin/nvcc $BASE ${EXTRA[$2]} -c $1/cuda_$2.cu -o $1/$2.o > $1/$2.log 2>&1
  echo "$1 $2 rc=$?"
}
for b in route_rows full rows8 rows32 attention; do
  build A $b /work/serving/wt-b &
  build B $b /work/serving/research/b35/applied &
done
wait
