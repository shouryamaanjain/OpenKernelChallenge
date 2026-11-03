#!/bin/bash
cd /work/muse_moe_w4a16
echo "== xlab102 grid80 $(date -u +%H:%M:%S)"
XLAB_GRID=80 timeout 1800 python -u tools/runlab_local.py sub_xlab102.py > profiles/xlab102_g80.log 2>&1
grep "xlab total\|^sum\|failed\|Error\|error:" profiles/xlab102_g80.log | head -20
echo "== xlab102 native $(date -u +%H:%M:%S)"
timeout 1800 python -u tools/runlab_local.py sub_xlab102.py > profiles/xlab102_native.log 2>&1
grep "xlab total\|^sum\|failed\|Error\|error:" profiles/xlab102_native.log | head -20
echo "== done $(date -u +%H:%M:%S)"
