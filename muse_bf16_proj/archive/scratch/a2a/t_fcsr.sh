#!/bin/bash
cd /work/muse_bf16_proj
for f in sub_l2hfcsr0 sub_l2hfcsr; do
  echo "== $f"
  timeout 900 python scratch/a2a/tl_eclk.py scratch/a2a/$f.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 4)" 2>&1 | grep -E '^TL|rank|rror' | tail -5
done
echo "== ctime base vs relaxed (H100, normal mode)"
timeout 900 python scratch/pp/ctime.py scratch/a2a/sub_fcsr.py pooler:128 "('lt', 3, (66, 15, 1, 0, 0, 5, 35, 0, 5))" "('wqxp', 4, 3, 4, 134616576, 2)" "('wqxp', 4, 3, 4, 134616576, 4)" 2>&1 | grep -E '^\[' | tail -4
echo "all done"
