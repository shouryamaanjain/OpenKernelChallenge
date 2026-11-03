#!/bin/bash
cd /work/muse_moe_w4a16
TI=$(python -c "import torch.utils.cpp_extension as c; print(' '.join('-I'+p for p in c.include_paths()))")
PI=$(python -c "import sysconfig; print('-I'+sysconfig.get_paths()['include'])")
FL="-DD1_PMAX=32 -DD1_LEAN -DD1_DQA -DD1_CHOIST -DD1_CRED -DD1_CPOLL2 -DD1_CPOLL3 -DD1_REDLEAN -DD1_ONEGEN -DD1_SSPR=16"
for v in "-DD1_NCW16 -DD1_BPIPE=32 -UD1_CPOLL2 -UD1_CPOLL3 -UD1_CHOIST -DD1_PPOLL=32"; do
  echo "== $v"
  nvcc -O3 -gencode=arch=compute_90a,code=sm_90a --use_fast_math -std=c++20 $TI $PI -D__CUDA_NO_HALF_OPERATORS__ -D__CUDA_NO_HALF_CONVERSIONS__ -D__CUDA_NO_BFLOAT16_CONVERSIONS__ -D__CUDA_NO_HALF2_OPERATORS__ $FL $v -Xptxas -v -c scratch/d1pair_test.cu -o /tmp/d1pair.o 2>&1 | grep -E "error" | head -6
done
