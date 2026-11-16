#!/bin/bash
# usage: cc.sh <srcdir-name> <variant> <out-prefix> [extra nvcc flags...]   (run inside okc-serve; CPU only)
# Copied from research/b74/sass/tools/cc.sh; B and the include path point at b77 / snap-X13.
# variant: route_rows (expert kernel, the JIT's route_rows build) | full (<=1024-token build)
# Flags = what load_jit passes (snap-X13 jit/utils/arch.py get_default_target_flags +
# toolchain.target_flags + get_activation_cuda_cflags + muse_spark_nvfp4_experts.py _jit_module):
#   -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr
#   --use_fast_math -DMAXM_N=20480 -DSCRATCH_PAIRS_N=20480 -DROW_SLOTS_N=1
# (-Xcompiler -fPIC is host-only; -Xptxas -v only adds the resource report.)
src=$1; var=$2; out=$3; shift 3
B=/work/serving/research/b77/wpath
cd $B/build
INC="-I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/snap-X13/python/sglang/kernels/jit/include"
case $var in
  route_rows) F="-DMAXM_N=20480 -DSCRATCH_PAIRS_N=20480 -DROW_SLOTS_N=1"; H=nvfp4_experts_launch.cuh; W="forward, (muse_spark_nvfp4_experts_route_rows_forward)";;
  full) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480"; H=nvfp4_experts_launch.cuh; W="forward, (muse_spark_nvfp4_experts_forward)";;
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
nice -n 19 /usr/local/cuda/bin/nvcc -cubin -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math $F "$@" -Xptxas -v $INC $out.cu -o $out.cubin > $out.log 2>&1
rc=$?
cuobjdump -sass $out.cubin > $out.sass
echo "$out rc=$rc"
