#!/bin/bash
cd /work/muse_moe_w4a16
echo "== d1ordH grid80 $(date -u +%H:%M:%S)"
D1AB_GRID=80 timeout 900 python -u tools/runlab_local.py sub_d1ordH.py 2>&1 | grep "d1ab"
echo "== d1ordH native $(date -u +%H:%M:%S)"
timeout 900 python -u tools/runlab_local.py sub_d1ordH.py 2>&1 | grep "d1ab"
echo "== done $(date -u +%H:%M:%S)"
