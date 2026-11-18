#!/bin/bash
# Nsight Compute on the prefill expert kernel (wt-next "full" build), inside okc-serve. The bench script takes
# /work/.gpu.lock itself, so this must NOT be wrapped in flock. Profiles the 16 launches (1024 tokens each) of the
# first (warm-up) call of one window, busiest rank, full section set + extra tensor/L2/TMA metrics.
set -e
OUT=/work/serving/rig/stage_b/ncu_prefill
EXTRA=sm__pipe_tensor_op_hmma_type_hmma_hgmma_qgmma_cycles_active.avg.pct_of_peak_sustained_active,\
sm__pipe_tensor_cycles_active.avg.pct_of_peak_sustained_active,\
sm__inst_executed_pipe_tensor_op_gmma.sum,\
sm__issue_active.avg.pct_of_peak_sustained_active,\
smsp__issue_active.avg.pct_of_peak_sustained_active,\
lts__t_sectors_srcunit_tex_op_read.sum.per_second,\
lts__t_bytes.sum.per_second,\
l1tex__m_xbar2l1tex_read_bytes.sum.per_second,\
l1tex__m_xbar2l1tex_read_bytes_mem_global_op_tma_ld.sum.per_second,\
dram__bytes_read.sum.per_second,\
dram__throughput.avg.pct_of_peak_sustained_elapsed,\
lts__throughput.avg.pct_of_peak_sustained_elapsed,\
sm__pipe_fma_cycles_active.avg.pct_of_peak_sustained_active,\
sm__pipe_alu_cycles_active.avg.pct_of_peak_sustained_active,\
sm__pipe_shared_cycles_active.avg.pct_of_peak_sustained_active
cd /tmp
PYTHONPATH=/work/serving/wt-next/python ncu --kernel-name regex:moe_kernel --launch-skip 0 --launch-count 16 \
  --set full --metrics "$EXTRA" --import-source no -o "$OUT" -f \
  python /work/serving/rig/bench/experts_prefill.py \
  --routes /work/serving/rig/real/analysis/routes_prompt_night1.npy --busiest --windows 1 --reps 2
