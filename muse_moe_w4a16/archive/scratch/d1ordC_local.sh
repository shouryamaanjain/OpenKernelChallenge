#!/bin/bash
cd /work/muse_moe_w4a16
echo "== d1ordC native $(date -u +%H:%M:%S)"
timeout 900 python -u tools/runlab_local.py sub_d1ordC.py 2>&1 | grep "d1ab"
echo "== done $(date -u +%H:%M:%S)"
