#!/bin/bash
cd /work/muse_bf16_proj
flock /work/.gpu.lock true
timeout 1500 python scratch/runs34/stress_dg.py scratch/runs34/sub_v169.py "('dg', 128, 80, 4, 21103)" "('dg', 128, 80, 4, 21102)" "('dg', 128, 80, 4, 1107)" 2>&1 | grep -E 'worst|rror|Traceback'
echo ISO_DONE
