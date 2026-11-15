#!/bin/bash
src=$1; out=$2; shift 2
cd /work/serving/research/b64/sass/build
nice -n 19 /usr/local/cuda/bin/nvcc -ptx -gencode=arch=compute_90a,code=compute_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math "$@" -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/wt-j/python/sglang/kernels/jit/include $src -o $out.ptx
echo rc=$?
