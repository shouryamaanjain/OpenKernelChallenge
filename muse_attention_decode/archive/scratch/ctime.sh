#!/bin/bash
# usage: ctime.sh <sub.py>... : nvcc compile time of each module's CUDA source
cd /work/muse_attention_decode
for f in "$@"; do
  v=$(basename $f .py)
  python3 - $f > /tmp/ct_$v.cu << 'PY'
import sys
s = open(sys.argv[1]).read()
a = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
b = s.index('"""', a)
print(s[a:b])
PY
  t0=$(date +%s.%N)
  nvcc -O3 -gencode=arch=compute_90a,code=sm_90a -std=c++20 -isystem /opt/sglang/lib/python3.12/site-packages/torch/include -isystem /opt/sglang/lib/python3.12/site-packages/torch/include/torch/csrc/api/include -isystem /usr/include/python3.12 -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options -fPIC -c /tmp/ct_$v.cu -o /tmp/ct_$v.o 2>&1 | grep -i " error" | head -3
  t1=$(date +%s.%N)
  python3 -c "print(\"$v\", round($t1 - $t0, 1), \"s\")"
done
