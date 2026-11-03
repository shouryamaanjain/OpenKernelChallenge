#!/bin/bash
# isolation runs of exp32's fixed wq stagger twins + their bases (one process per candidate)
cd /work/muse_bf16_proj
F=${1:-scratch/runs33/exp32.py}
while read -r layer m cand; do
  r=$(timeout 600 python scratch/runs32/wqdbg/one.py $F $layer $m "$cand" 30 2>&1 | grep -E "^OK|failed|rror" | head -2 | tr '\n' ' ')
  echo "$layer m=$m $cand -> $r"
done <<'L'
qkv_gate 32 ('wq', 32, 1, 3, 16, 12, 1, 4, 1)
qkv_gate 32 ('wq', 32, 1, 3, 16, 12, 1, 4, 1, 0, 0, 0, 0, 1)
qkv_gate 32 ('wq', 32, 1, 3, 16, 12, 1, 4, 1, 0, 0, 0, 0, 2)
qkv_gate 32 ('wq', 32, 1, 3, 16, 16, 1, 4, 1, 0, 0, 0, 0, 1)
qkv_gate 32 ('wq', 32, 1, 3, 16, 16, 1, 4, 1, 0, 0, 0, 0, 2)
unpooler 32 ('wq', 32, 1, 1, 12, 16, 1, 4, 1)
unpooler 32 ('wq', 32, 1, 1, 12, 16, 1, 4, 1, 0, 0, 0, 0, 1)
unpooler 32 ('wq', 32, 1, 1, 12, 16, 1, 4, 1, 0, 0, 0, 0, 2)
unpooler 32 ('wq', 32, 1, 1, 12, 12, 1, 4, 1, 0, 0, 0, 0, 1)
unpooler 32 ('wq', 32, 1, 1, 12, 12, 1, 4, 1, 0, 0, 0, 0, 2)
unpooler 128 ('wqx', 4, 3, 2, 134615168)
L
