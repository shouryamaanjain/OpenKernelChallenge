#!/bin/bash
# usage (in container): bash regs.sh SRCMODULE VAR [FLAGS...]  -> ptxas register / spill report per kernel
cd /work/muse_decode_layer/dev
python -c "
import sys; sys.path.insert(0,'/work/muse_decode_layer/dev')
import importlib; m = importlib.import_module('$1')
open('/tmp/regs_src_$$.cu','w').write(getattr(m, '$2'))
"
shift 2
T=/opt/sglang/lib/python3.12/site-packages/torch
nvcc -O3 -std=c++20 -gencode=arch=compute_90a,code=sm_90a -Xptxas -v "$@" -c /tmp/regs_src_$$.cu -I$T/include -I$T/include/torch/csrc/api/include -I/usr/include/python3.12 -o /tmp/regs_src_$$.o 2>&1 | grep -E "Compiling entry|registers|spill" | sed 's/ptxas info    : //'
