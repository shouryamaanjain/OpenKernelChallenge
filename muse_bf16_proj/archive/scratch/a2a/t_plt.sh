#!/bin/bash
cd /work/muse_bf16_proj
for c in "('wqxp', 4, 3, 4, 134616576, 2)" "('wqxp', 4, 3, 4, 134616704, 2)" "('wqxp', 4, 3, 4, 134616576, 4)" "('wqxp', 4, 3, 4, 134616704, 4)"; do
  timeout 300 python scratch/a2a/tl.py scratch/a2a/sub_l2hplt.py pooler:128 "$c" 2>&1 | grep -E '^TL|rank|rror' | tail -6
done
echo "all done"
