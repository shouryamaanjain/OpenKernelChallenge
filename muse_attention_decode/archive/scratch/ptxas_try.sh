#!/bin/bash
# usage: ptxas_try.sh <sub.py> : build the module's cuda.cu standalone with ptxas -v; print attn8p lines
set -e
NAME=$(basename $1 .py)
python3 - "$1" > /tmp/ptx_try_$NAME.cu << 'PY'
import sys, re
s = open(sys.argv[1]).read()
a = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
b = s.index('"""', a)
print(s[a:b])
PY
nvcc -O3 -gencode=arch=compute_90a,code=sm_90a -std=c++20 -Xptxas -v -isystem /opt/sglang/lib/python3.12/site-packages/torch/include -isystem /opt/sglang/lib/python3.12/site-packages/torch/include/torch/csrc/api/include -isystem /usr/include/python3.12 -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options -fPIC -c /tmp/ptx_try_$NAME.cu -o /tmp/ptx_try_$NAME.o 2>&1 | grep -E "C75|rror|attn8p|registers|spill" | grep -B0 -A2 "attn8p\|C75\|rror" | head -12
