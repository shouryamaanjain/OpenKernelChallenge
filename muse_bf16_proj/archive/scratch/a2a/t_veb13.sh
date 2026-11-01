#!/bin/bash
cd /work/muse_bf16_proj
timeout 400 python scratch/a2a/dbg_veb2.py scratch/a2a/sub_veb10.py unpooler:128 "('wqxp', 4, 3, 2, 134623232, 0)" 2>&1 | grep -E "VEBDBG2|rror" | tail -2
echo "start $(date -u +%T)"
timeout 400 python scratch/pp/onecand.py scratch/a2a/sub_veb10.py unpooler:128 "('wqxp', 4, 3, 2, 134623232, 0)" 2>&1 | grep -E "ONECAND|rror" | tail -2
timeout 400 python scratch/pp/onecand.py scratch/a2a/sub_veb10.py pooler:128 "('wqxp', 4, 3, 4, 134624768, 2)" 2>&1 | grep -E "ONECAND|rror" | tail -2
echo "exact done $(date -u +%T)"
timeout 900 python scratch/a2a/tl.py scratch/a2a/sub_l2hv10.py unpooler:128 "('wqxp', 4, 3, 2, 134615040, 0)" "('wqxp', 4, 3, 2, 134623232, 0)" "('wqxp', 4, 3, 2, 201723904, 0)" 2>&1 | grep -E '^TL|rror' | tail -4
timeout 900 python scratch/a2a/tl.py scratch/a2a/sub_l2hv10.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" "('wqxp', 4, 3, 4, 134624768, 2)" "('wqxp', 4, 3, 4, 201725440, 2)" 2>&1 | grep -E '^TL|rror' | tail -4
echo "l2h done $(date -u +%T)"
timeout 900 python scratch/pp/ctime.py scratch/a2a/sub_veb10.py unpooler:128 "('wqxp', 4, 3, 2, 134615040, 0)" "('wqxp', 4, 3, 2, 134623232, 0)" "('wqx', 4, 3, 2, 134615040)" 2>&1 | grep -E "^\[|rror" | tail -2
timeout 900 python scratch/pp/ctime.py scratch/a2a/sub_veb10.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" "('wqxp', 4, 3, 4, 134624768, 2)" "('lt', 3, (66, 15, 1, 0, 0, 5, 35, 0, 5))" 2>&1 | grep -E "^\[|rror" | tail -2
echo "all done $(date -u +%T)"
