#!/bin/bash
# compile src/wqy_body.cu (or $BODY) standalone with a given WQY_LIST and show ptxas resource usage / warnings
# usage: ptxcheck.sh "X(5, 3, 2, 0) ..." [extra nvcc flags]   (output object: scratch/agent_m256/build/wqy_pc.o)
LIST="$1"; shift
cd /work/muse_bf16_proj
BODY=${BODY:-src/wqy_body.cu}
B=scratch/agent_m256/build
PYI=$(python -c "import torch, sysconfig; from torch.utils.cpp_extension import include_paths; print(' '.join('-I'+p for p in include_paths()) + ' -I' + sysconfig.get_paths()['include'])")
echo "#define WQY_LIST(X) $LIST" > $B/wqy_pc.cu
cat $BODY >> $B/wqy_pc.cu
nvcc -O3 -gencode=arch=compute_90a,code=sm_90a -DD9_LAYOUT -std=c++20 $PYI -Xptxas=-v "$@" -c $B/wqy_pc.cu -o $B/wqy_pc.o 2>&1 | grep -v "^$" | grep -i "wqy\|registers\|spill\|warn\|error\|C75" | head -40
