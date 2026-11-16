#!/bin/bash
# usage: cc.sh <srcdir-name> <variant> <out-prefix>   (run inside okc-serve; CPU only)
# variant: rows8 | rows32 | full | route_rows (expert kernel) | attn (verify attention) | lending
src=$1; var=$2; out=$3
B=/work/serving/research/b74/sass
cd $B/build
INC="-I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/snap-X10/python/sglang/kernels/jit/include"
case $var in
  route_rows) F="-DMAXM_N=20480 -DSCRATCH_PAIRS_N=20480 -DROW_SLOTS_N=1"; H=nvfp4_experts_launch.cuh; W="forward, (muse_spark_nvfp4_experts_route_rows_forward)";;
  full) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480"; H=nvfp4_experts_launch.cuh; W="forward, (muse_spark_nvfp4_experts_forward)";;
  rows32) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480 -DA_PATH_ONLY -DMPASS -DEARLYARR"; H=nvfp4_experts_launch.cuh; W="forward, (muse_spark_nvfp4_experts_forward)";;
  rows8) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480 -DA_PATH_ONLY -DEARLYARR"; H=nvfp4_experts_launch.cuh; W="forward, (muse_spark_nvfp4_experts_forward)";;
  attn) F=""; H=verify_attention.cuh; W="forward, (muse_spark_verify_attention_forward));
TVM_FFI_DLL_EXPORT_TYPED_FUNC(max_active_clusters, (muse_spark_verify_attention_max_active_clusters)";;
esac
cat > $out.cu <<EOT
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include "$B/$src/$H"
namespace sglang {
TVM_FFI_DLL_EXPORT_TYPED_FUNC($W);
}  // namespace sglang
EOT
nice -n 19 /usr/local/cuda/bin/nvcc -cubin -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math $F -Xptxas -v $INC $out.cu -o $out.cubin > $out.log 2>&1
rc=$?
cuobjdump -sass $out.cubin > $out.sass
echo "$out rc=$rc"
