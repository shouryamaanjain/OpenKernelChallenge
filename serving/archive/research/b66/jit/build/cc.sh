#!/bin/bash
# usage: cc.sh <name> [extra flags]   (run inside okc-serve); writes <name>.cubin/.log/.sass
n=$1; shift
cd /work/serving/research/b66/jit/build
nice -n 19 /usr/local/cuda/bin/nvcc -cubin -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr "$@" -Xptxas -v -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/wt-j/python/sglang/kernels/jit/include $n.cu -o $n.cubin > $n.log 2>&1
rc=$?
echo "$n rc=$rc"
[ $rc = 0 ] && cuobjdump -sass $n.cubin > $n.sass && cuobjdump --dump-resource-usage $n.cubin > $n.res
