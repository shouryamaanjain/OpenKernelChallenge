#!/bin/bash
# VEF (VE pass before the main loop) vs VEE picks, H100 ctime (container)
cd /work/muse_bf16_proj
S=scratch/runs31/sub_v119vf.py
F=$((1<<45))
run() { local lm=$1; shift; local args=(); for c in "$@"; do args+=("('rd', $c)"); done; python scratch/pp/ctime.py $S $lm "${args[@]}" 2>&1 | grep -v "warning\|deprecated\|^13101\|stack frame\|^\s*$" | grep "^\[\|fail" | tail -4; }
run o:1 "1, 2, 8, 1, 274890490085" "1, 2, 8, 1, $((274890490085+F))" "1, 2, 8, 1, 12583141"
run o:8 "1, 2, 8, 1, 274890490085" "1, 2, 8, 1, $((274890490085+F))" "1, 2, 8, 1, 8388837"
run unpooler:8 "1, 2, 8, 4, 274890489957" "1, 2, 8, 4, $((274890489957+F))"
run unpooler:1 "1, 2, 8, 4, 274890489957" "1, 2, 8, 4, $((274890489957+F))"
run qkv_gate:1 "1, 1, 16, 1, 274886296165" "1, 1, 16, 1, $((274886296165+F))"
run pooler:1 "1, 1, 16, 1, 274886296293" "1, 1, 16, 1, $((274886296293+F))"
