#!/bin/bash
cd /work/muse_moe_w4a16
echo "== grid 80 $(date -u +%H:%M:%S)"
XLAB_GRID=80 timeout 1500 python -u tools/runlab_local.py sub_xlab100.py
echo "== native $(date -u +%H:%M:%S)"
timeout 1500 python -u tools/runlab_local.py sub_xlab100.py
echo "== done $(date -u +%H:%M:%S)"
