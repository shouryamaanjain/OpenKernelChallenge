#!/bin/bash
# exp40h = exp38 + wq "GW + small head" twin (and its chunked no-head control) for unpooler m=32: isolation, then the
# full validation if clean (only CHECKED on the H200 if tonight's [diag] rps shows a copy-size effect)
cd /work/muse_bf16_proj
F=scratch/runs33/exp40h.py
{
for spec in "unpooler 32 ('wq', 32, 1, 1, 3, 16, 1, 4, 1, 0, 0, 0, 2)" "unpooler 32 ('wq', 32, 1, 1, 3, 16, 1, 4, 1, 0, 0, 0, 2, 0, 1)" "unpooler 32 ('wq', 32, 1, 1, 12, 16, 1, 4, 1)"; do
  set -- $spec; layer=$1; m=$2; shift 2; cand="$*"
  r=$(flock /work/.gpu.lock timeout 600 python scratch/runs32/wqdbg/one.py $F $layer $m "$cand" 30 2>&1 | grep -E "^OK|failed|rror" | head -2 | tr '\n' ' ')
  echo "$layer m=$m $cand -> $r"
done
} > scratch/runs33/iso_exp40h.log 2>&1
if ! grep -q -E 'failed|rror' scratch/runs33/iso_exp40h.log && [ $(grep -c "OK" scratch/runs33/iso_exp40h.log) -ge 3 ]; then
  flock /work/.gpu.lock scratch/runs31/val_v144.sh $F > scratch/runs33/val_exp40h.log 2>&1
fi
echo "chain done $(date -u +%T)" > scratch/runs33/chain_exp40h.done
