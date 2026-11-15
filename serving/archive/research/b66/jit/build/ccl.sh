#!/bin/bash
# lineinfo variant: cc.sh with -lineinfo, outputs <name>_li.* and nvdisasm line-annotated sass
n=$1; shift
cd /work/serving/research/b66/jit/build
cp $n.cu ${n}_li.cu
nice -n 19 /usr/local/cuda/bin/nvcc -cubin -lineinfo -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr "$@" -Xptxas -v -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/wt-j/python/sglang/kernels/jit/include ${n}_li.cu -o ${n}_li.cubin > ${n}_li.log 2>&1
rc=$?
echo "${n}_li rc=$rc"
[ $rc = 0 ] && nvdisasm -g -c ${n}_li.cubin > ${n}_li.lsass 2>/dev/null; cuobjdump -sass ${n}_li.cubin > ${n}_li.sass
