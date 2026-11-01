#!/bin/bash
# local judge timing: finalized-knob v338 (final6 base) vs v347 (keell0renz MoE knobs + bnd7 + YBF), 2 rounds
cd /work/muse_decode_layer
until grep -q DONE dev/q347_kprof.log 2>/dev/null; do sleep 10; done
for f in sub_v338k.py sub_v347k.py sub_v338k.py sub_v347k.py; do
  echo "=== $f $(date -u +%H:%M:%S)"
  python3 dev/run_judge.py /work/muse_decode_layer $f --no-tests --sub-only 2>&1 | grep -E "submission  |^load|prepare" | cut -c1-200
done
echo DONE
