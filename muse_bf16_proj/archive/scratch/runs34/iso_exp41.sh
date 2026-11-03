#!/bin/bash
# isolation of exp41's mq LW twins (one process per candidate under the GPU lock, 300 s timeout each)
cd /work/muse_bf16_proj
F=scratch/runs34/exp41.py
while read -r layer m cand; do
  [ -z "$layer" ] && continue
  r=$(flock /work/.gpu.lock timeout 300 python scratch/runs32/wqdbg/one.py $F $layer $m "$cand" 30 2>&1 | grep -E "^OK|failed|rror|Timeout" | head -2 | tr '\n' ' ')
  echo "$layer m=$m $cand -> ${r:-NO OUTPUT (timeout?)} $(date -u +%T)"
done <<'LIST'
pooler 32 ('mq', 4, 1, 8, 2, 8, 1, 16640)
unpooler 32 ('mq', 4, 2, 4, 2, 4, 1, 16640)
qkv_gate 32 ('mq', 4, 2, 4, 2, 4, 1, 16640, 3)
o 32 ('mq', 4, 2, 4, 2, 4, 1, 16640)
unpooler 16 ('mq', 2, 2, 6, 2, 6, 1, 16640)
pooler 16 ('mq', 2, 1, 8, 2, 8, 1, 16640)
pooler 16 ('mq', 2, 1, 8, 2, 8, 1, 49408)
LIST
echo "iso done $(date -u +%T)"
