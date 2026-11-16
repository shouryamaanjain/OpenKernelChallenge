#!/bin/bash
# usage: cc.sh <srcdir-name> <variant> <out-prefix> [extra nvcc flags...]   (inside okc-serve; CPU only)
# The JIT's flags for each build of muse_spark_nvfp4_experts (snap-X13 ops/moe/muse_spark_nvfp4_experts.py _variant /
# _jit_module, jit/utils/arch.py): -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3
# --expt-relaxed-constexpr --use_fast_math -DMAXM_N=<1024 | 20480> -DSCRATCH_PAIRS_N=20480 + the variant's flags.
src=$1; var=$2; out=$3; shift 3
B=/work/serving/research/b77/w16
cd $B/build
INC="-I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/snap-X13/python/sglang/kernels/jit/include"
W="forward, (muse_spark_nvfp4_experts_forward)"
case $var in
  route_rows) F="-DMAXM_N=20480 -DSCRATCH_PAIRS_N=20480 -DROW_SLOTS_N=1"; W="forward, (muse_spark_nvfp4_experts_route_rows_forward)";;
  full) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480";;
  rows32) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480 -DA_PATH_ONLY -DMPASS -DEARLYARR";;
  rows8) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480 -DA_PATH_ONLY -DEARLYARR";;
esac
cat > $out.cu <<EOT
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include "$B/$src/nvfp4_experts_launch.cuh"
namespace sglang {
TVM_FFI_DLL_EXPORT_TYPED_FUNC($W);
}  // namespace sglang
EOT
nice -n 19 /usr/local/cuda/bin/nvcc -cubin -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math $F "$@" -Xptxas -v $INC $out.cu -o $out.cubin > $out.log 2>&1
rc=$?
cuobjdump -sass $out.cubin > $out.sass
cuobjdump -res-usage $out.cubin > $out.res 2>&1
echo "$out rc=$rc"
