#!/bin/bash
cd /work/muse_bf16_proj
timeout 1500 python scratch/a2a/tl.py scratch/a2a/sub_pl2.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" "('wqxp', 4, 3, 4, 134616576, 3)" "('wqxp', 4, 3, 4, 134616064, 2)" 2>&1 | grep -E "TL|rank"
for r in 1 2; do timeout 1500 python scratch/pp/tunelog.py scratch/a2a/sub_pl2.py pooler:128 2>&1 | grep -E "\[tune\]|rror" | cut -c1-500; done
