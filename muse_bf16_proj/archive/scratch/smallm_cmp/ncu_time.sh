#!/bin/bash
# Precise kernel durations for small differences: ncu gpu__time_duration with base clocks locked and caches flushed
# before every launch (cold L2), 3 warm-up + N measured launches per config, all under one GPU-lock acquisition.
# usage (host): docker exec --privileged okc bash /work/muse_bf16_proj/scratch/smallm_cmp/ncu_time.sh tag N "layer m name" ...
cd /work/muse_bf16_proj/scratch/smallm_cmp
mkdir -p ncu
tag=$1; N=$2; shift 2
CFGS=("$@")
for cfg in "${CFGS[@]}"; do read -r L M NM <<< "$cfg"; NCU_LAUNCHES=1 python3 ncu_one.py $L $M $NM > /dev/null 2>&1; done
exec 9>/work/.gpu.lock
flock 9
for cfg in "${CFGS[@]}"; do
  read -r L M NM <<< "$cfg"
  NCU_LAUNCHES=$((N + 3)) timeout 600 ncu --kernel-name regex:'^(kern|rrt|v18s_gemv|smtrace_gemv|v18d_native_gemv|qs_literal_owner5_decode5_gemv|r3_qkv16_qkv_gate_push_d9_cap6_a_m32x_q_gemv|m16trace_59fcb5b72994_gemv|r3_o32_o_direct_a_ol_projection|routertail_small_kernel)$' \
      --launch-skip 3 --launch-count $N --clock-control base --cache-control all --metrics gpu__time_duration.sum --csv --page raw \
      python3 ncu_one.py $L $M $NM > ncu/t_${tag}_${L}_${M}_${NM}.csv 2>&1
done
flock -u 9
python3 ncu_sum.py "$tag"
