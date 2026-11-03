#!/bin/bash
# after exp31's validation: exp32 isolation runs, then (only if clean) its full validation
cd /work/muse_bf16_proj
while [ ! -f scratch/runs33/val_exp31.done ]; do sleep 10; done
echo "start $(date -u +%T)"
flock /work/.gpu.lock bash scratch/runs33/iso_exp32.sh scratch/runs33/exp32.py > scratch/runs33/iso_exp32.log 2>&1
echo "iso exit $? $(date -u +%T)"
if ! grep -q -E 'failed|rror' scratch/runs33/iso_exp32.log && [ $(grep -c "OK" scratch/runs33/iso_exp32.log) -ge 11 ]; then
  flock /work/.gpu.lock scratch/runs31/val_v144.sh scratch/runs33/exp32.py > scratch/runs33/val_exp32.log 2>&1
  echo "val exit $? $(date -u +%T)"
else
  echo "iso failures: no validation"
fi
echo "chain done $(date -u +%T)" > scratch/runs33/chain_exp32.done
