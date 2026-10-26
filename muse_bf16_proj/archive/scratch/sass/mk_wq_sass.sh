#!/bin/bash
# usage: scratch/sass/mk_wq_sass.sh out_name "X(128, 2, 2, 9, 5, 2, 1)" [extra flags]
name=$1; list=$2; shift 2
cat > /home/ubuntu/okc-work/muse_bf16_proj/scratch/sass/_wq_one.cu << EOT
#define WQ_LIST(X) $list
#include "/work/muse_bf16_proj/src/wq.cu"
EOT
docker exec okc bash -lc "cd /tmp && /usr/local/cuda/bin/nvcc -DD9_LAYOUT $* -DTORCH_EXTENSION_NAME=x -DTORCH_API_INCLUDE_EXTENSION_H -isystem /opt/sglang/lib/python3.12/site-packages/torch/include -isystem /opt/sglang/lib/python3.12/site-packages/torch/include/torch/csrc/api/include -isystem /usr/local/cuda/include -isystem /usr/include/python3.12 -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options -fPIC -O3 -gencode=arch=compute_90a,code=sm_90a -std=c++20 -cubin /work/muse_bf16_proj/scratch/sass/_wq_one.cu -o /tmp/$name.cubin 2>&1 | grep -E 'error|C75' ; /usr/local/cuda/bin/cuobjdump -sass /tmp/$name.cubin > /work/muse_bf16_proj/scratch/sass/$name.sass"
wc -l /home/ubuntu/okc-work/muse_bf16_proj/scratch/sass/$name.sass
