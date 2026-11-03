#!/bin/bash
# isolation runs of exp30's m=16 occupancy combo twins + the stagger twins (one process per candidate)
cd /work/muse_bf16_proj
F=${1:-scratch/runs32/exp30.py}
while read -r layer m cand; do
  r=$(timeout 600 python scratch/runs32/wqdbg/one.py $F $layer $m "$cand" 30 2>&1 | grep -E "^OK|failed|rror" | head -2 | tr '\n' ' ')
  echo "$layer m=$m $cand -> $r"
done <<'L'
o 16 ('rd', 2, 1, 8, 1, 13510798890533987)
o 16 ('rd', 2, 1, 8, 1, 153122387339019363)
unpooler 16 ('rd', 2, 1, 8, 1, 13510798890533987)
unpooler 16 ('rd', 2, 1, 8, 1, 153122387339019363)
unpooler 16 ('rd', 2, 1, 8, 1, 9007199296717923)
unpooler 16 ('rd', 2, 1, 8, 1, 13511073768440931)
unpooler 16 ('rd', 2, 1, 8, 1, 9007474174624867)
pooler 16 ('rd', 2, 1, 16, 1, 13510798890517603)
pooler 16 ('rd', 2, 1, 16, 1, 153122387339002979)
pooler 16 ('rd', 2, 1, 16, 1, 9007199296701539)
pooler 16 ('rd', 2, 1, 16, 1, 13511073768424547)
pooler 16 ('rd', 2, 1, 16, 1, 9007474174608483)
qkv_gate 16 ('rd', 2, 1, 8, 2, 9007474174616675)
qkv_gate 16 ('rd', 2, 1, 8, 2, 13511073801978979)
pooler 32 ('mq', 4, 1, 8, 2, 8, 1, 4352)
o 128 ('og', 128, 1, 1, 8, 1, 4096)
L
