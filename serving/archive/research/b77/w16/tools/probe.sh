#!/bin/bash
# usage: probe.sh <srcdir-name> <variant> <out-prefix>: shared-memory layout constants via an incomplete-template error
src=$1; var=$2; out=$3
B=/work/serving/research/b77/w16
cd $B/build
INC="-I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/snap-X13/python/sglang/kernels/jit/include"
case $var in
  route_rows) F="-DMAXM_N=20480 -DSCRATCH_PAIRS_N=20480 -DROW_SLOTS_N=1";;
  full) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480";;
  rows32) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480 -DA_PATH_ONLY -DMPASS -DEARLYARR";;
  rows8) F="-DMAXM_N=1024 -DSCRATCH_PAIRS_N=20480 -DA_PATH_ONLY -DEARLYARR";;
esac
cat > $out.cu <<EOT
#include "$B/$src/nvfp4_experts_launch.cuh"
namespace sglang {
namespace {
template <int SMEM_BYTES_, int SIZEOF_SCHED_, int NSLOT_, int SLOT_, int PART_OFF_, int BAR_OFF_, int SCHED_OFF_>
struct Show;
Show<SMEM_BYTES, (int)sizeof(Sched), NSLOT, SLOT, PART_OFF, BAR_OFF, SCHED_OFF> show_layout;
}  // namespace
}  // namespace sglang
EOT
nice -n 19 /usr/local/cuda/bin/nvcc -cubin -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math $F $INC $out.cu -o /dev/null > $out.log 2>&1
grep -o "Show<[^>]*>" $out.log | head -1 | sed "s/^/$out: /"
grep "static assertion\|error" $out.log | grep -v "incomplete type\|Show<" | sed "s/^/$out: /" | head -5
