#!/bin/bash
cd /work/muse_bf16_proj
for f in sub_l2hfr sub_l2hfe; do
  echo "== $f"
  timeout 900 python scratch/a2a/tl_eclk.py scratch/a2a/$f.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" 2>&1 | grep -E '^TL|rank|rror' | tail -5
done
echo "== paired A/B relaxed vs relaxed+early (normal mode, H100)"
timeout 1500 python scratch/a2a/ab_two.py scratch/a2a/sub_fr.py scratch/a2a/sub_fe.py "pooler:128:('wqxp', 4, 3, 4, 134616576, 2)" "pooler:128:('wqxp', 4, 3, 4, 134616576, 4)" 2>&1 | grep -E '^AB|rror' | tail -3
echo "all done"
