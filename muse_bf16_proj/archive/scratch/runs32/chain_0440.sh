#!/bin/bash
# GPU job chain (each step takes the GPU lock): stagger-twin isolation runs -> full exp30 validation -> nearby speeds
cd /work/muse_bf16_proj
flock /work/.gpu.lock bash scratch/runs32/wqdbg/iso.sh scratch/runs32/exp30.py > scratch/runs32/wqdbg/iso_exp30.log 2>&1
echo "iso done $(date -u +%T)" >> scratch/runs32/chain_0440.log
if grep -q -E "failed|rror" scratch/runs32/wqdbg/iso_exp30.log; then echo "iso FAILURES: not validating exp30" >> scratch/runs32/chain_0440.log; else
  flock /work/.gpu.lock scratch/runs31/val_v144.sh scratch/runs32/exp30.py > scratch/runs32/val_exp30.log 2>&1
  echo "val exp30 done $(date -u +%T)" >> scratch/runs32/chain_0440.log
fi
flock /work/.gpu.lock timeout 2400 python scratch/runs32/nearspeed.py scratch/runs32/exp26.py > scratch/runs32/nearspeed_exp26.log 2>&1
echo "nearspeed done $(date -u +%T)" >> scratch/runs32/chain_0440.log
