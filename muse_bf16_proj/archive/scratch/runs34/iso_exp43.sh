#!/bin/bash
cd /work/muse_bf16_proj
F=scratch/runs34/exp43.py
while read -r layer m cand; do
  [ -z "$layer" ] && continue
  r=$(flock /work/.gpu.lock timeout 300 python scratch/runs32/wqdbg/one.py $F $layer $m "$cand" 30 2>&1 | grep -E "^OK|failed|rror|Timeout" | head -2 | tr '\n' ' ')
  echo "$layer m=$m $cand -> ${r:-NO OUTPUT (timeout?)} $(date -u +%T)"
done <<'LIST'
o 16 ('mq', 2, 1, 4, 2, 4, 1, 131328)
unpooler 16 ('mq', 2, 1, 4, 2, 4, 1, 131328)
pooler 16 ('mq', 2, 1, 4, 2, 4, 1, 131328, 2)
qkv_gate 16 ('mq', 2, 1, 4, 2, 4, 1, 131328, 2)
LIST
echo "iso done $(date -u +%T)"
