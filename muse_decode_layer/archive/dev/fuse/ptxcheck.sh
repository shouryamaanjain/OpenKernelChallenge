#!/bin/bash
# usage: ptxcheck.sh sub_vXX.py  -> compiles its MOE_SRC with -Xptxas -v and prints wgmma / register / spill info
python3 - "$1" <<'PY'
import re, sys
s = open(sys.argv[1]).read()
m = re.search(r'\nMOE_SRC = r"""(.*?)"""\n', s, re.S)
open("/home/ubuntu/okc-work/muse_decode_layer/dev/fuse/_moe_check.cu", "w").write(m.group(1))
PY
docker exec -e EXTRA="$EXTRA" okc bash -lc "cd /work/muse_decode_layer/dev/fuse && /usr/local/cuda/bin/nvcc -isystem /opt/sglang/lib/python3.12/site-packages/torch/include -isystem /opt/sglang/lib/python3.12/site-packages/torch/include/torch/csrc/api/include -isystem /usr/local/cuda/include -isystem /usr/include/python3.12 -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ --expt-relaxed-constexpr --compiler-options '-fPIC' -O3 -gencode=arch=compute_90a,code=sm_90a --use_fast_math -std=c++20 $EXTRA -Xptxas -v -c _moe_check.cu -o /tmp/_moe_check.o 2>&1 | grep -E 'C75|Used|spill|error' | head"
