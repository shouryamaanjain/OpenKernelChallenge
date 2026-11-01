#!/bin/bash
cd /work/muse_bf16_proj
timeout 1500 python scratch/a2a/tl.py scratch/a2a/sub_veb2.py unpooler:128 "('wqxp', 4, 3, 2, 134615040, 0)" "('wqxp', 4, 3, 2, 134623232, 0)" "('wqxp', 4, 3, 2, 134615072, 0)" "('wqxp', 4, 3, 2, 134623264, 0)" "('wqxp', 4, 3, 2, 201723936, 0)" 2>&1 | grep -E '^TL|rror' | tail -6
timeout 1500 python scratch/a2a/tl.py scratch/a2a/sub_veb2.py pooler:128 "('wqxp', 4, 3, 4, 134616576, 2)" "('wqxp', 4, 3, 4, 134624768, 2)" "('wqxp', 4, 3, 4, 134616608, 2)" "('wqxp', 4, 3, 4, 134624800, 2)" "('wqxp', 4, 3, 4, 201725472, 2)" 2>&1 | grep -E '^TL|rror' | tail -6
