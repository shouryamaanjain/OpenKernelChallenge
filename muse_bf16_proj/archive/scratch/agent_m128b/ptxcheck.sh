#!/bin/bash
# compile src/wqx_body.cu (or $BODY) standalone with a given WQX_LIST and show ptxas resource usage / warnings
# usage: ptxcheck.sh "X(7, 6, 2, 0) ..." [extra nvcc flags]   (output object: scratch/agent_m128b/build/wqx_pc.o)
LIST="$1"; shift
cd /work/muse_bf16_proj
BODY=${BODY:-src/wqx_body.cu}
B=scratch/agent_m128b/build
PYI=$(python -c "import torch, sysconfig; from torch.utils.cpp_extension import include_paths; print(' '.join('-I'+p for p in include_paths()) + ' -I' + sysconfig.get_paths()['include'])")
echo "#define WQX_LIST(X) $LIST" > $B/wqx_pc.cu
cat $BODY >> $B/wqx_pc.cu
nvcc -O3 -gencode=arch=compute_90a,code=sm_90a -DD9_LAYOUT -std=c++20 $PYI -Xptxas=-v "$@" -c $B/wqx_pc.cu -o $B/wqx_pc.o 2>&1 | grep -v "^$" | grep -i "wqx\|registers\|spill\|warn\|error\|C75" | head -40
