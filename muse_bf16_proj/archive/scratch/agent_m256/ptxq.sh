#!/bin/bash
# compile src/wqq_body.cu with a given WQQ_LIST and show ptxas resource usage / warnings
LIST="$1"; shift
cd /work/muse_bf16_proj
B=scratch/agent_m256/build
PYI=$(python -c "import torch, sysconfig; from torch.utils.cpp_extension import include_paths; print(' '.join('-I'+p for p in include_paths()) + ' -I' + sysconfig.get_paths()['include'])")
echo "#define WQQ_LIST(X) $LIST" > $B/wqq_pc.cu
cat src/wqq_body.cu >> $B/wqq_pc.cu
nvcc -O3 -gencode=arch=compute_90a,code=sm_90a -DD9_LAYOUT -std=c++20 $PYI -Xptxas=-v "$@" -c $B/wqq_pc.cu -o $B/wqq_pc.o 2>&1 | grep -v "^$" | grep -i "wqq\|registers\|spill\|error\|C75" | grep -v "deprecated" | head -40
