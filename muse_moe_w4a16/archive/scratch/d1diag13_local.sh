#!/bin/bash
cd /work/muse_moe_w4a16
for f in sub_d1diag1.py sub_d1diag3.py; do
echo "== $f $(date -u +%H:%M:%S)"
timeout 700 python -u tools/runlab_local.py $f 2>&1 | grep -E "d1diag E=2 #0|failed|rror" | head -6
done
echo "== done $(date -u +%H:%M:%S)"
