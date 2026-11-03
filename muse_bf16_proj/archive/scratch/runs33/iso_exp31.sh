#!/bin/bash
# isolation runs of exp31's wqx stagger twins (one process per candidate) + their bases
cd /work/muse_bf16_proj
F=${1:-scratch/runs33/exp31.py}
while read -r layer m cand; do
  r=$(timeout 600 python scratch/runs32/wqdbg/one.py $F $layer $m "$cand" 30 2>&1 | grep -E "^OK|failed|rror" | head -2 | tr '\n' ' ')
  echo "$layer m=$m $cand -> $r"
done <<'L'
unpooler 128 ('wqx', 4, 3, 2, 134615040)
unpooler 128 ('wqx', 4, 3, 2, 134615168)
unpooler 128 ('wqx', 4, 3, 2, 134615552)
unpooler 128 ('wqx', 5, 6, 2, 134352896)
unpooler 128 ('wqx', 5, 6, 2, 134353024)
unpooler 128 ('wqx', 5, 6, 2, 134353408)
L
