#!/bin/bash
cd /work/muse_moe_w4a16
echo "== xlab105 grid80 $(date -u +%H:%M:%S)"
XLAB_GRID=80 timeout 600 python -u tools/runlab_local.py sub_xlab105.py > profiles/xlab105_g80.log 2>&1
grep "xlab total\|^sum\|failed\|Error\|error:" profiles/xlab105_g80.log | head -20
echo "== xlab105 native $(date -u +%H:%M:%S)"
timeout 600 python -u tools/runlab_local.py sub_xlab105.py > profiles/xlab105_native.log 2>&1
grep "xlab total\|^sum\|failed\|Error\|error:" profiles/xlab105_native.log | head -20
echo "== done $(date -u +%H:%M:%S)"
