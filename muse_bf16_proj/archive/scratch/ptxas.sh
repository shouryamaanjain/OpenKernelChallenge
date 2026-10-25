#!/bin/bash
# usage: scratch/ptxas.sh sub_vN.py  -> ptxas -v info for the CUDA_SRC in the file
f=$1
python3 - "$f" << 'PY'
import sys, re
s = open(sys.argv[1]).read()
src = s[s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'):]
src = src[:src.index('"""')]
open('/tmp/ptxas_src.cu', 'w').write(src)
PY
docker cp /tmp/ptxas_src.cu okc:/tmp/ptxas_src.cu >/dev/null
docker exec okc bash -lc 'cd /tmp && /usr/local/cuda/bin/nvcc -DTORCH_EXTENSION_NAME=x -DTORCH_API_INCLUDE_EXTENSION_H -isystem /opt/sglang/lib/python3.12/site-packages/torch/include -isystem /opt/sglang/lib/python3.12/site-packages/torch/include/torch/csrc/api/include -isystem /usr/local/cuda/include -isystem /usr/include/python3.12 -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options -fPIC -O3 -arch=sm_90a -std=c++20 -Xptxas -v -c ptxas_src.cu -o /tmp/ptxas_src.o 2>&1 | grep -E "Compiling entry|registers|spill" | paste - - - | sed -E "s/ptxas info\s*://g" | cut -c1-300'
