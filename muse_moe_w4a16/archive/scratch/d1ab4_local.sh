#!/bin/bash
cd /work/muse_moe_w4a16
echo "== d1ab4 native $(date -u +%H:%M:%S)"
timeout 600 python -u tools/runlab_local.py sub_d1ab4.py 2>&1 | grep "d1ab" 
echo "== d1ab4 grid80 $(date -u +%H:%M:%S)"
D1AB_GRID=80 timeout 600 python -u tools/runlab_local.py sub_d1ab4.py 2>&1 | grep "d1ab"
echo "== done $(date -u +%H:%M:%S)"
