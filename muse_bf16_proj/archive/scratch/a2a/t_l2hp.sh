#!/bin/bash
cd /work/muse_bf16_proj
timeout 1200 python scratch/a2a/tl.py scratch/a2a/sub_l2hp.py unpooler:128 "('wqxp', 4, 3, 2, 134615040, 0)" "('wqxp', 4, 3, 2, 168169472, 0)" "('wqxp', 4, 3, 2, 136712192, 0)" "('wqxp', 4, 3, 2, 138809344, 0)" "('wqxp', 4, 3, 2, 137236480, 0)" "('wqxp', 4, 3, 2, 201723904, 0)" 2>&1 | grep -E '^TL|rror' | tail -7
echo "all done $(date -u +%T)"
