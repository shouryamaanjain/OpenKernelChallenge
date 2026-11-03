#!/bin/bash
cd /work/muse_moe_w4a16
echo "== xlab101 native $(date -u +%H:%M:%S)"
timeout 1500 python -u tools/runlab_local.py sub_xlab101.py 2>&1 | grep -v Warning | grep "xlab\|Error\|error\|Trace"
echo "== xlab101 grid80 $(date -u +%H:%M:%S)"
XLAB_GRID=80 timeout 1500 python -u tools/runlab_local.py sub_xlab101.py 2>&1 | grep -v Warning | grep "xlab\|Error\|error\|Trace"
echo "== done $(date -u +%H:%M:%S)"
