#!/bin/bash
# Source-level ncu of the prefill expert kernel: the wt-next "full" build plus -lineinfo (the bench's --variants hook
# appends it to the JIT flags; SASS is unchanged), all 16 launches of the first call, source counters + warp states.
# No cache flush and no clock lock between passes (closer to back-to-back launches). The bench takes the GPU lock.
set -e
OUT=/work/serving/rig/stage_b/ncu_lineinfo
cd /tmp
PYTHONPATH=/work/serving/wt-next/python ncu --kernel-name regex:moe_kernel --launch-skip 0 --launch-count 16 \
  --section SourceCounters --section WarpStateStats --section SpeedOfLight --section LaunchStats \
  --cache-control none --clock-control none --import-source yes -o "$OUT" -f \
  python /work/serving/rig/stage_b/experts_prefill_sb.py \
  --routes /work/serving/rig/real/analysis/routes_prompt_night1.npy --busiest --windows 1 --reps 2 --variants=-lineinfo
