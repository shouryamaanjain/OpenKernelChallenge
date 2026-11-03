#!/bin/bash
cd /work/muse_moe_w4a16
echo "== xlab109 native $(date -u +%H:%M:%S)"
timeout 900 python -u tools/runlab_local.py sub_xlab109.py 2>&1 | grep -E "xlab|failed|Error|error" | head -40
echo "== done $(date -u +%H:%M:%S)"
