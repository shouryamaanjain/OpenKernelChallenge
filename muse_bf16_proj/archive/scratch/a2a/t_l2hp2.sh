#!/bin/bash
cd /work/muse_bf16_proj
for a in 134615040 168169472 136712192 138809344 137236480 201723904; do
  timeout 150 python scratch/a2a/tl.py scratch/a2a/sub_l2hp.py unpooler:128 "('wqxp', 4, 3, 2, $a, 0)" 2>&1 | grep -E '^TL|rror' | tail -2
  echo "abl $a rc=${PIPESTATUS[0]} $(date -u +%T)"
done
echo "all done"
