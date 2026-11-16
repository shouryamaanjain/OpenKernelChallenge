#!/bin/bash
# print smem layout constants of a source dir for a variant: smemq.sh <srcdir> <variant>
src=$1; var=$2
cd /work/serving/research/b68/replica2/build
case $var in
  route_rows) F="-DMAXM_N=20480 -DSCRATCH_PAIRS_N=20480 -DROW_SLOTS_N=1";;
  full) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480";;
  rows32) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480 -DA_PATH_ONLY -DMPASS -DEARLYARR";;
  rows8) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480 -DA_PATH_ONLY -DEARLYARR";;
esac
cat > q_$var.cu <<EOT
#include <cstdio>
#include "/work/serving/research/b68/replica2/$src/nvfp4_experts.cuh"
int main() {
  using namespace sglang;
  printf("$var: SLOT=%d NSLOT=%d RING=%d PART_OFF=%d BAR_OFF=%d DESC_OFF=%d SCHED_OFF=%d sizeof(Sched)=%d SMEM_BYTES=%d spare=%d STAGE2=%d\n",
    SLOT, NSLOT, NSLOT*SLOT, PART_OFF, BAR_OFF, DESC_OFF, SCHED_OFF, (int)sizeof(Sched), SMEM_BYTES, 232448-SMEM_BYTES, 2*NCW*TOPK*64*16);
  return 0;
}
EOT
nice -n 19 /usr/local/cuda/bin/nvcc -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O1 --expt-relaxed-constexpr $F -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/wt-m/python/sglang/kernels/jit/include q_$var.cu -o q_$var -L/opt/sglang/lib/python3.12/site-packages/tvm_ffi/lib -ltvm_ffi -Xlinker -rpath=/opt/sglang/lib/python3.12/site-packages/tvm_ffi/lib 2>&1 | grep -v warning | head -5
./q_$var
