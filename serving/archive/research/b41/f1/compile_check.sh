#!/bin/bash
# Batch 41 F1: CPU-only nvcc build of the three specialisations Muse uses, with load_jit's flags (arch.py defaults:
# no fast-math), then their SASS and resource usage. Run in okc-serve, and only while no rig server runs:
#   docker exec -e CUDA_VISIBLE_DEVICES= okc-serve bash /work/serving/research/b41/f1/compile_check.sh
# Output: research/b41/f1/compile/{h4096_w,h8192_w,h8192_nw}.{o,log,sass}.
set -u
HERE=/work/serving/research/b41/f1
TREE=${TREE:-/work/serving/wt-b}
OUT=$HERE/compile
mkdir -p $OUT
BASE="-Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr \
 -Xptxas=-v -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I$TREE/python/sglang/kernels/jit/include"
HDR='#include <tvm/ffi/container/tensor.h>\n#include <tvm/ffi/dtype.h>\n#include <tvm/ffi/error.h>\n#include <tvm/ffi/extra/c_env_api.h>\n#include <tvm/ffi/function.h>\n'
for spec in "h4096_w 4096 true" "h8192_w 8192 true" "h8192_nw 8192 false"; do
  set -- $spec
  printf "$HDR#include \"$HERE/tree/python/sglang/kernels/jit/csrc/muse_spark/rms_norm_torch_order.cuh\"\nnamespace sglang {\nTVM_FFI_DLL_EXPORT_TYPED_FUNC(rms_norm_torch_order, (MuseSparkRMSNormTorchOrder<$2, $3, true>::run));\n}\n" > $OUT/$1.cu
  nice -n 19 /usr/local/cuda/bin/nvcc $BASE -c $OUT/$1.cu -o $OUT/$1.o > $OUT/$1.log 2>&1
  rc=$?
  /usr/local/cuda/bin/cuobjdump -sass $OUT/$1.o > $OUT/$1.sass 2>&1
  echo "$1: nvcc rc=$rc; $(grep -o 'Used [0-9]* registers[^\"]*' $OUT/$1.log | head -1); spills: $(grep -c 'spill stores [1-9]' $OUT/$1.log)"
  # One FFMA per element in the sum of squares: 32 (H 4096) or 64 (H 8192) before the first SHFL.
  awk '/SHFL.DOWN/ {exit} /FFMA/ {n++} END {print "   FFMA before the first SHFL.DOWN:", n+0}' $OUT/$1.sass
  echo "   MUFU.RSQ: $(grep -c 'MUFU.RSQ' $OUT/$1.sass), FMUL: $(grep -c ' FMUL' $OUT/$1.sass), F2F/F2FP.BF16: $(grep -cE 'F2FP.BF16|F2F.BF16' $OUT/$1.sass)"
done
