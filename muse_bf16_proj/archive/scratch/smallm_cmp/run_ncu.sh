#!/bin/bash
# ncu comparison (one GPU-lock acquisition). usage (host):
#   docker exec --privileged okc bash /work/muse_bf16_proj/scratch/smallm_cmp/run_ncu.sh tag "layer m name" ...
cd /work/muse_bf16_proj/scratch/smallm_cmp
mkdir -p ncu
tag=$1; shift
CFGS=("$@")
# build first (outside the lock)
for cfg in "${CFGS[@]}"; do read -r L M N <<< "$cfg"; python3 ncu_one.py $L $M $N > /dev/null 2>&1; done
exec 9>/work/.gpu.lock
flock 9
for cfg in "${CFGS[@]}"; do
  read -r L M N <<< "$cfg"
  timeout 300 ncu --kernel-name regex:'^(kern|v18s_gemv|smtrace_gemv|v18d_native_gemv|qs_literal_owner5_decode5_gemv|r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_gemv|m16trace_59fcb5b72994_gemv|r3_o32_o_direct_a_ol_projection)$' \
      --launch-skip 2 --launch-count 1 --clock-control none --cache-control all \
      --section SpeedOfLight --section WarpStateStats --section SchedulerStats --section Occupancy --section LaunchStats \
      --section MemoryWorkloadAnalysis --page details --print-details all \
      python3 ncu_one.py $L $M $N > ncu/${tag}_${L}_${M}_${N}.txt 2>&1
done
flock -u 9
