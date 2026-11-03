#!/bin/bash
# isolation of exp42's mq OCC twins (one process per candidate under the GPU lock, 300 s timeout each)
cd /work/muse_bf16_proj
F=scratch/runs34/exp42.py
while read -r layer m cand; do
  [ -z "$layer" ] && continue
  r=$(flock /work/.gpu.lock timeout 300 python scratch/runs32/wqdbg/one.py $F $layer $m "$cand" 30 2>&1 | grep -E "^OK|failed|rror|Timeout" | head -2 | tr '\n' ' ')
  echo "$layer m=$m $cand -> ${r:-NO OUTPUT (timeout?)} $(date -u +%T)"
done <<'LIST'
pooler 32 ('mq', 4, 1, 4, 2, 4, 1, 131328, 2)
pooler 32 ('mq', 4, 2, 2, 2, 4, 1, 65792, 4)
unpooler 32 ('mq', 4, 1, 4, 2, 4, 1, 131328)
unpooler 32 ('mq', 4, 2, 2, 2, 4, 1, 65792, 2)
qkv_gate 32 ('mq', 4, 1, 4, 2, 4, 1, 131328, 2)
qkv_gate 32 ('mq', 4, 2, 2, 2, 4, 1, 65792, 4)
o 32 ('mq', 4, 1, 4, 2, 4, 1, 131328)
o 32 ('mq', 4, 2, 2, 2, 4, 1, 65792, 2)
LIST
echo "iso done $(date -u +%T)"
