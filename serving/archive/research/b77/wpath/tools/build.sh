#!/bin/bash
# build.sh: the authoritative route_rows build of snap-X13 (x13_route_rows), the same with
# -lineinfo for source mapping (x13_route_rows_li), and the PTX of the route_rows build.
# CPU only: CUDA_VISIBLE_DEVICES is empty inside the container exec.
T=/work/serving/research/b77/wpath/tools
docker exec -e CUDA_VISIBLE_DEVICES= okc-serve bash $T/cc.sh src_x13 route_rows x13_route_rows
docker exec -e CUDA_VISIBLE_DEVICES= okc-serve bash $T/cc.sh src_x13 route_rows x13_route_rows_li -lineinfo
docker exec -e CUDA_VISIBLE_DEVICES= okc-serve bash -c "cd /work/serving/research/b77/wpath/build && nice -n 19 /usr/local/cuda/bin/nvcc -ptx -gencode=arch=compute_90a,code=compute_90a -DSGL_CUDA_ARCH=900 -std=c++20 -O3 --expt-relaxed-constexpr --use_fast_math -DMAXM_N=20480 -DSCRATCH_PAIRS_N=20480 -DROW_SLOTS_N=1 -I/opt/sglang/lib/python3.12/site-packages/tvm_ffi/include -I/work/serving/snap-X13/python/sglang/kernels/jit/include x13_route_rows.cu -o x13_route_rows.ptx; echo ptx rc=\$?"
