#!/bin/bash
# layout.sh SRC VARIANT OUT: host program printing the expert kernel's shared-memory / param layout (run in okc-serve)
src=$1; var=$2; out=$3
B=/work/serving/research/b74/sass; cd $B/build
INC="-I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/snap-X10/python/sglang/kernels/jit/include"
case $var in
  route_rows) F="-DMAXM_N=20480 -DSCRATCH_PAIRS_N=20480 -DROW_SLOTS_N=1";;
  full) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480";;
  rows32) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480 -DA_PATH_ONLY -DMPASS -DEARLYARR";;
  rows8) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480 -DA_PATH_ONLY -DEARLYARR";;
esac
cat > $out.cu <<EOT
#include <cstdio>
#include <cstddef>
#include "$B/$src/nvfp4_experts.cuh"
int main() {
  using namespace sglang;
  printf("$var: sizeof(Sched)=%d SCHED_OFF=%d SMEM_BYTES=%d sizeof(Params)=%d sizeof(Desc)=%d NBARS=%d\n",
         (int)sizeof(Sched), SCHED_OFF, SMEM_BYTES, (int)sizeof(Params), (int)sizeof(Desc), NBARS);
  return 0;
}
EOT
nice -n 19 /usr/local/cuda/bin/nvcc -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O1 --expt-relaxed-constexpr $F $INC $out.cu -o $out.bin -lcuda > $out.log 2>&1 && ./$out.bin || { echo "$var layout build failed"; tail -5 $out.log; }
