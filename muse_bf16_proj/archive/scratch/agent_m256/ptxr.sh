#!/bin/bash
# compile src/rtzy.cu with a given RTZ_LIST and show ptxas resource usage / warnings
LIST="$1"; shift
cd /work/muse_bf16_proj
B=scratch/agent_m256/build
PYI=$(python -c "import torch, sysconfig; from torch.utils.cpp_extension import include_paths; print(' '.join('-I'+p for p in include_paths()) + ' -I' + sysconfig.get_paths()['include'])")
printf '#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n#define RTZ_LIST %s\n' "$LIST" > $B/rtzy_pc.cu
cat src/rtzy.cu >> $B/rtzy_pc.cu
nvcc -O3 -gencode=arch=compute_90a,code=sm_90a -std=c++20 $PYI -Xptxas=-v "$@" -c $B/rtzy_pc.cu -o $B/rtzy_pc.o 2>&1 | grep -v "^$" | grep -i "rtzy\|registers\|spill\|error\|C75" | grep -v "deprecated" | head -40
