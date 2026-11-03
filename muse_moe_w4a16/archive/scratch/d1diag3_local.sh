#!/bin/bash
cd /work/muse_moe_w4a16
echo "== d1diag3 native $(date -u +%H:%M:%S)"
timeout 700 python -u tools/runlab_local.py sub_d1diag3.py 2>&1 | grep -E "d1diag|failed|rror" | head -30
echo "== done $(date -u +%H:%M:%S)"
