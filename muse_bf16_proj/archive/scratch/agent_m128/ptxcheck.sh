#!/bin/bash
# compile src/wqg_body.cu standalone with a given WQG_LIST and show ptxas resource usage / warnings
# usage: ptxcheck.sh "X(2, 8, 6, 2, 2, 0) ..." [extra nvcc flags]
LIST="$1"; shift
cd /work/muse_bf16_proj
PYI=$(python -c "import torch, sysconfig; from torch.utils.cpp_extension import include_paths; print(' '.join('-I'+p for p in include_paths()) + ' -I' + sysconfig.get_paths()['include'])")
echo "#define WQG_LIST(X) $LIST" > /tmp/wqg_pc.cu
cat src/wqg_body.cu >> /tmp/wqg_pc.cu
nvcc -O3 -gencode=arch=compute_90a,code=sm_90a -DD9_LAYOUT -std=c++20 $PYI -Xptxas=-v "$@" -c /tmp/wqg_pc.cu -o /tmp/wqg_pc.o 2>&1 | grep -v "^$" | grep -i "wqg\|registers\|spill\|warn\|error\|C75" | head -40
