#!/bin/bash
cd /work/muse_bf16_proj
F=scratch/runs33/exp37b.py
{
for spec in "qkv_gate 1 ('rd', 1, 1, 16, 1, 301741175075766885)" "qkv_gate 8 ('rd', 1, 1, 16, 1, 13511073801962213)" "pooler 1 ('rd', 1, 1, 16, 1, 13511073801962213)" "unpooler 16 ('rd', 2, 2, 4, 1, 13511073768409137)"; do
  set -- $spec; layer=$1; m=$2; shift 2; cand="$*"
  r=$(flock /work/.gpu.lock timeout 600 python scratch/runs32/wqdbg/one.py $F $layer $m "$cand" 30 2>&1 | grep -E "^OK|failed|rror" | head -2 | tr '\n' ' ')
  echo "$layer m=$m $cand -> $r"
done
} > scratch/runs33/iso_exp37b.log 2>&1
if ! grep -q -E 'failed|rror' scratch/runs33/iso_exp37b.log && [ $(grep -c "OK" scratch/runs33/iso_exp37b.log) -ge 4 ]; then
  flock /work/.gpu.lock scratch/runs31/val_v144.sh $F > scratch/runs33/val_exp37b.log 2>&1
fi
echo "chain done $(date -u +%T)" > scratch/runs33/chain_exp37b.done
