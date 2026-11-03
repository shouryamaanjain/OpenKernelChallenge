#!/bin/bash
cd /work/muse_bf16_proj
F=scratch/runs33/exp38.py
{
for spec in "pooler 8 ('rd', 1, 1, 16, 1, 13511073801963749)" "qkv_gate 16 ('rd', 2, 1, 4, 4, 13511073802011747)" "pooler 8 ('rd', 1, 1, 16, 1, 9007474174593253)" "qkv_gate 16 ('rd', 2, 1, 4, 4, 13511073768457315)"; do
  set -- $spec; layer=$1; m=$2; shift 2; cand="$*"
  r=$(flock /work/.gpu.lock timeout 600 python scratch/runs32/wqdbg/one.py $F $layer $m "$cand" 30 2>&1 | grep -E "^OK|failed|rror" | head -2 | tr '\n' ' ')
  echo "$layer m=$m $cand -> $r"
done
} > scratch/runs33/iso_exp38.log 2>&1
if ! grep -q -E 'failed|rror' scratch/runs33/iso_exp38.log && [ $(grep -c "OK" scratch/runs33/iso_exp37b.log) -ge 4 ]; then
  flock /work/.gpu.lock scratch/runs31/val_v144.sh $F > scratch/runs33/val_exp38.log 2>&1
fi
echo "chain done $(date -u +%T)" > scratch/runs33/chain_exp38.done
