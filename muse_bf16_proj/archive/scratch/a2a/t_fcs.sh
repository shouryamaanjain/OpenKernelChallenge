#!/bin/bash
cd /work/muse_bf16_proj
timeout 600 python scratch/pp/onecand.py scratch/a2a/sub_fcs.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" 2>&1 | grep -E "ONECAND|rror" | tail -1
timeout 600 python scratch/a2a/tl.py scratch/a2a/sub_l2hfcs.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" "('wqxp', 4, 3, 4, 134616576, 4)" 2>&1 | grep -E '^TL|rank|rror'
timeout 600 python scratch/pp/ctime.py scratch/a2a/sub_fcs.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" "('wqxp', 4, 3, 4, 134616576, 4)" "('lt', 3, (66, 15, 1, 0, 0, 5, 35, 0, 5))" 2>&1 | grep -E "^\[|rror" | tail -2
timeout 600 python scratch/pp/ctime.py scratch/a2a/sub_rel1.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" "('wqxp', 4, 3, 4, 134616576, 4)" "('lt', 3, (66, 15, 1, 0, 0, 5, 35, 0, 5))" 2>&1 | grep -E "^\[|rror" | tail -2 | sed "s/^/base /"
echo "all done"
