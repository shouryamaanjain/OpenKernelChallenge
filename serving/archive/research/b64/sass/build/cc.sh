#!/bin/bash
# usage: cc.sh <src.cu> <out-prefix> <extra -D flags...>
src=$1; out=$2; shift 2
cd /work/serving/research/b64/sass/build
nice -n 19 /usr/local/cuda/bin/nvcc -cubin -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math "$@" -Xptxas -v -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/wt-j/python/sglang/kernels/jit/include $src -o $out.cubin > $out.log 2>&1
echo "rc=$?"
grep -A2 "moe_kernel" $out.log | head -6
cuobjdump -sass $out.cubin > $out.sass
