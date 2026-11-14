#!/bin/bash
# CPU-only nvcc builds (no GPU: CUDA_VISIBLE_DEVICES empty; niced) of the route-row build of the wt-b snapshot (base)
# and of base + d2_test_delay.diff without the flag (nodelay) and with -DTEST_PACK_ROUND_DELAY_NS=2000 / 20000,
# plus the 8-slot full build of base and nodelay. Run inside okc-serve only when no rig server runs.
cd /work/serving/research/b29/compile
if pgrep -f 'l[a]unch_server' > /dev/null; then echo "a rig server is running: not compiling"; exit 1; fi
FL="-Xcompiler -fPIC -gencode=arch=compute_90a,code=sm_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/wt-b/python/sglang/kernels/jit/include"
RR="-DMAXM_N=8192 -DROW_SLOTS_N=1"
build() {  # dir, build name, flags
  CUDA_VISIBLE_DEVICES= nice -n 19 /usr/local/cuda/bin/nvcc $FL $3 -c $1/cuda_$2.cu -o $1/$2.o > $1/$2.log 2>&1
  echo "$1 $2 rc=$?"
}
build base route_rows "$RR" &
build nodelay route_rows "$RR" &
build d2000 route_rows "$RR -DTEST_PACK_ROUND_DELAY_NS=2000" &
build d20000 route_rows "$RR -DTEST_PACK_ROUND_DELAY_NS=20000" &
wait
build base full "-DMAXM_N=1024" &
build nodelay full "-DMAXM_N=1024" &
wait
