#!/bin/bash
# usage: cc.sh <srcdir-name> <variant> <out-prefix> [extra flags]   (inside okc-serve; compile only)
src=$1; var=$2; out=$3; shift 3; X="$*"
cd /work/serving/research/b68/nx36/build
case $var in
  route_rows) F="-DMAXM_N=20480 -DSCRATCH_PAIRS_N=20480 -DROW_SLOTS_N=1"; W=muse_spark_nvfp4_experts_route_rows_forward;;
  full) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480"; W=muse_spark_nvfp4_experts_forward;;
  rows32) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480 -DA_PATH_ONLY -DMPASS -DEARLYARR"; W=muse_spark_nvfp4_experts_forward;;
  rows8) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480 -DA_PATH_ONLY -DEARLYARR"; W=muse_spark_nvfp4_experts_forward;;
esac
cat > $out.cu <<EOT
#include <tvm/ffi/container/tensor.h>
#include <tvm/ffi/dtype.h>
#include <tvm/ffi/error.h>
#include <tvm/ffi/extra/c_env_api.h>
#include <tvm/ffi/function.h>
#include "/work/serving/research/b68/nx36/$src/nvfp4_experts_launch.cuh"
namespace sglang {
TVM_FFI_DLL_EXPORT_TYPED_FUNC(forward, ($W));
}  // namespace sglang
EOT
nice -n 19 /usr/local/cuda/bin/nvcc -cubin -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math $F $X -Xptxas -v -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/wt-m/python/sglang/kernels/jit/include $out.cu -o $out.cubin > $out.log 2>&1
rc=$?
cuobjdump -sass $out.cubin | awk '/Function :/{on=($3 ~ /moe_kernel/)} on' | sed -E 's/_GLOBAL__N__[0-9a-f_]+[a-z_0-9]*cu_[0-9a-f]+//g; s/_INTERNAL_[0-9a-f_]+[a-z_0-9]*cu_[0-9a-f]+//g' > $out.moe.sass
echo "$out rc=$rc $(grep -A2 'Compiling entry.*moe_kernel' $out.log | grep -o '[0-9]* bytes stack frame, [0-9]* bytes spill stores, [0-9]* bytes spill loads' | head -1) $(grep -A3 'Compiling entry.*moe_kernel' $out.log | grep -o 'Used [0-9]* registers' ) instr=$(grep -c '^ */\*[0-9a-f]\{4,\}\*/' $out.moe.sass)"
