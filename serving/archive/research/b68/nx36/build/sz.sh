#!/bin/bash
# usage: sz.sh <srcdir> <extra flags>: prints SMEM_BYTES, sizeof(Sched), TILE_PAD_ROWS via compile errors (compile only)
src=$1; shift; X="$*"
cd /work/serving/research/b68/nx36/build
cat > sz_$src.cu <<EOT
#include <tvm/ffi/container/tensor.h>
#include "/work/serving/research/b68/nx36/$src/nvfp4_experts_launch.cuh"
namespace sglang { namespace {
template <int A, int B, int C, int D> struct Show;
Show<SMEM_BYTES, (int)sizeof(Sched), TILE_PAD_ROWS, (int)sizeof(Params)> show;
} }
EOT
/usr/local/cuda/bin/nvcc -c -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 --expt-relaxed-constexpr -DMAXM_N=20480 -DSCRATCH_PAIRS_N=20480 -DROW_SLOTS_N=1 $X -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/wt-m/python/sglang/kernels/jit/include sz_$src.cu -o /dev/null 2>&1 | grep -o 'Show<[^>]*>' | head -1
