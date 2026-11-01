#!/bin/bash
cd /work/muse_bf16_proj
for v in 1 2 3; do
timeout 600 python scratch/pp/onecand.py scratch/a2a/sub_rel$v.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 4)" 2>&1 | grep -E "ONECAND|rror" | tail -1 | sed "s/^/rel$v /"
timeout 600 python scratch/a2a/tl.py scratch/a2a/sub_l2hrel$v.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" "('wqxp', 4, 3, 4, 134616576, 4)" 2>&1 | grep -E '^TL|rank|rror' | sed "s/^/rel$v /"
timeout 600 python scratch/pp/ctime.py scratch/a2a/sub_rel$v.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" "('wqxp', 4, 3, 4, 134616576, 4)" "('lt', 3, (66, 15, 1, 0, 0, 5, 35, 0, 5))" 2>&1 | grep -E "^\[|rror" | tail -2 | sed "s/^/rel$v /"
done
echo "all done"
