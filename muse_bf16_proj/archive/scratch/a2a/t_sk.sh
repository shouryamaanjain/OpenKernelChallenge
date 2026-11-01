#!/bin/bash
cd /work/muse_bf16_proj
timeout 900 python scratch/a2a/tl.py scratch/a2a/sub_l2hsk.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" "('wqxp', 4, 3, 4, 134616576, 3)" "('wqxp', 4, 3, 4, 134616576, 4)" "('wqxp', 4, 3, 4, 134616576, 5)" "('wqxp', 4, 3, 4, 134616576, 6)" 2>&1 | grep -E '^TL|rror' | tail -5
timeout 900 python scratch/pp/ctime.py scratch/a2a/sub_sk.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" "('wqxp', 4, 3, 4, 134616576, 3)" "('wqxp', 4, 3, 4, 134616576, 4)" "('wqxp', 4, 3, 4, 134616576, 5)" "('wqxp', 4, 3, 4, 134616576, 6)" "('lt', 3, (66, 15, 1, 0, 0, 5, 35, 0, 5))" 2>&1 | grep -E "^\[|rror" | tail -2
echo "all done"
