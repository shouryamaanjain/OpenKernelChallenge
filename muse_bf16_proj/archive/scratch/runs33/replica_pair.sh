#!/bin/bash
# local judge replica (run.py takes the GPU lock itself for its timing phase: NOT wrapped in flock): exp30i vs exp32
cd /work/muse_bf16_proj
for f in scratch/runs32/exp30i.py scratch/runs33/exp32.py; do
  echo "== $f $(date -u +%T)"
  timeout 1500 python /work/harness/run.py /work/muse_bf16_proj $f --no-tests 2>&1 | grep -E "GEOMEAN|geomean|LOAD|load |speedup|\[tune\] (unpooler m=128|qkv_gate m=32|unpooler m=32|qkv_gate m=128)" | tail -16
done
echo "done $(date -u +%T)"
