#!/bin/bash
# exp30 (rebuilt) isolation runs, then (only if clean) the full validation
cd /work/muse_bf16_proj
echo "start $(date -u +%T)"
flock /work/.gpu.lock bash scratch/runs32/wqdbg/iso2.sh scratch/runs32/exp30.py > scratch/runs32/wqdbg/iso_exp30.log 2>&1
echo "iso2 exit $? $(date -u +%T)"
if ! grep -q -E 'failed|rror' scratch/runs32/wqdbg/iso_exp30.log; then
  flock /work/.gpu.lock scratch/runs31/val_v144.sh scratch/runs32/exp30.py > scratch/runs32/val_exp30.log 2>&1
  echo "val exit $? $(date -u +%T)"
else
  echo "iso failures: no validation"
fi
echo "chain2 done $(date -u +%T)" > scratch/runs32/chain2.done
