#!/bin/bash
cd /work/muse_bf16_proj
timeout 600 python scratch/pp/onecand.py scratch/a2a/sub_o.py o:128 "('wqxp', 4, 3, 2, 134615040, 0)" 2>&1 | grep -E "ONECAND|rror" | tail -2
timeout 600 python scratch/pp/ctime.py scratch/a2a/sub_o.py o:128 "('wqxp', 4, 3, 2, 134615040, 0)" "('og', 128, 1, 1, 8, 1)" 2>&1 | grep -E "^\[|rror" | tail -2
timeout 600 python scratch/a2a/tl.py scratch/a2a/sub_l2ho.py o:128 "('wqxp', 4, 3, 2, 134615040, 0)" "('wqxp', 4, 3, 2, 201723904, 0)" 2>&1 | grep -E '^TL|rror' | tail -2
echo "all done"
