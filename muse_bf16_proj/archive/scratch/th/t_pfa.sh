#!/bin/bash
# PFA (prefetch all units into L2 at t=0) vs base picks, H100 ctime (container)
cd /work/muse_bf16_proj
S=scratch/runs31/sub_v119pf.py
P=$((1<<44))
run() { local lm=$1; shift; local args=(); for c in "$@"; do args+=("('rd', $c)"); done; python scratch/pp/ctime.py $S $lm "${args[@]}" 2>&1 | grep -v "warning\|deprecated\|^13101\|stack frame\|^\s*$" | tail -4; }
run qkv_gate:1 "1, 1, 16, 1, 274886296165" "1, 1, 16, 1, $((274886296165+P))" "1, 1, 16, 1, 8389221" "1, 1, 16, 1, $((8389221+P))"
run qkv_gate:8 "1, 1, 16, 1, 274886296293" "1, 1, 16, 1, $((274886296293+P))"
run qkv_gate:16 "2, 1, 4, 4, 274886345827" "2, 1, 4, 4, $((274886345827+P))"
run o:1 "1, 2, 8, 1, 274890490085" "1, 2, 8, 1, $((274890490085+P))"
run o:8 "1, 2, 8, 1, 274890490085" "1, 2, 8, 1, $((274890490085+P))"
run unpooler:8 "1, 2, 8, 4, 274890489957" "1, 2, 8, 4, $((274890489957+P))"
