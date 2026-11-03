#!/bin/bash
# isolation test of every stagger twin of exp30 (one process per candidate: a sticky CUDA error cannot hide others)
cd /work/muse_bf16_proj
F=${1:-scratch/runs32/exp30.py}
while read -r layer m cand; do
  r=$(timeout 600 python scratch/runs32/wqdbg/one.py $F $layer $m "$cand" 30 2>&1 | grep -E "^OK|failed|rror" | head -2 | tr '\n' ' ')
  echo "$layer m=$m $cand -> $r"
done <<'L'
unpooler 32 ('wq', 32, 1, 1, 12, 16, 1, 4, 1, 0, 0, 0, 0, 4096)
unpooler 32 ('wq', 32, 1, 1, 12, 16, 1, 4, 1, 0, 0, 0, 0, 8192)
unpooler 32 ('wq', 32, 1, 1, 12, 12, 1, 4, 1, 0, 0, 0, 0, 4096)
unpooler 32 ('wq', 32, 1, 1, 12, 12, 1, 4, 1, 0, 0, 0, 0, 8192)
pooler 32 ('mq', 4, 1, 8, 4, 6, 1, 4352)
pooler 32 ('mq', 4, 1, 8, 4, 6, 1, 8448)
pooler 32 ('mq', 4, 1, 8, 2, 8, 1, 4352)
pooler 32 ('mq', 4, 1, 8, 2, 8, 1, 8448)
unpooler 16 ('mq', 2, 2, 6, 2, 6, 1, 4352)
unpooler 16 ('mq', 2, 2, 6, 2, 6, 1, 8448)
o 128 ('og', 128, 1, 1, 8, 1, 4096)
o 128 ('og', 128, 1, 1, 8, 1, 8192)
o 256 ('og', 256, 1, 1, 5, 1, 4096)
o 256 ('og', 256, 1, 1, 5, 1, 8192)
L
# dg stagger twins (in every Nov 3 build from exp20 on): long isolation runs
for c in "('dg', 128, 80, 4, 11107)" "('dg', 128, 80, 4, 21107)"; do
  r=$(timeout 600 python scratch/runs32/wqdbg/one.py $F qkv_gate 128 "$c" 300 2>&1 | grep -E "^OK|failed|rror" | head -2 | tr '\n' ' ')
  echo "qkv_gate m=128 $c x300 -> $r"
done
