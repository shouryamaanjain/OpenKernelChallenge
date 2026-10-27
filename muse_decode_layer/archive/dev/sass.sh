#!/bin/bash
# usage (in container): bash sass.sh SRCMODULE VAR OUT [FLAGS...]  -> SASS of moe8_kernel into OUT
cd /work/muse_decode_layer/dev
M=$1; V=$2; O=$3; shift 3
python -c "
import sys; sys.path.insert(0,'/work/muse_decode_layer/dev')
import importlib; m = importlib.import_module('$M')
open('/tmp/sass_src_$$.cu','w').write(getattr(m, '$V'))
"
T=/opt/sglang/lib/python3.12/site-packages/torch
nvcc -O3 -std=c++20 -gencode=arch=compute_90a,code=sm_90a "$@" -c /tmp/sass_src_$$.cu -I$T/include -I$T/include/torch/csrc/api/include -I/usr/include/python3.12 -o /tmp/sass_src_$$.o 2>&1 | grep -i error
cuobjdump -sass -fun '_ZN2m811moe8_kernelENS_6ParamsE' /tmp/sass_src_$$.o | sed 's@/\* 0x[0-9a-f]* \*/@@' | grep -v '^\s*$' > $O
wc -l $O
