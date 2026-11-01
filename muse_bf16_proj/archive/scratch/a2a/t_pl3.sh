#!/bin/bash
cd /work/muse_bf16_proj
timeout 1500 python scratch/pp/onecand.py scratch/a2a/sub_pl3.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" 2>&1 | grep -E "ONECAND|rror" | tail -2
timeout 1500 python scratch/pp/onecand.py scratch/a2a/sub_pl3.py pooler:77 "('wqxp', 4, 3, 4, 134616576, 1)" 2>&1 | grep -E "ONECAND|rror" | tail -2
timeout 1500 python scratch/a2a/tl.py scratch/a2a/sub_pl3.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" "('wqxp', 4, 3, 4, 134616576, 1)" 2>&1 | grep -E "TL|rank"
for f in sub_pl3 sub_pl2 sub_pl3 sub_pl2; do echo "== $f"; timeout 1500 python scratch/pp/tunelog.py scratch/a2a/$f.py pooler:128 2>&1 | grep -E "\[tune\]|rror" | cut -c1-500; done
