#!/bin/bash
cd /work/muse_bf16_proj
flock /work/.gpu.lock timeout 1200 python3 scratch/pp/ctime.py scratch/runs33/exp38.py pooler:8 "('rd', 1, 1, 16, 1, 9007474174593253)" "('rd', 1, 1, 16, 1, 13511073801963749)" 2>&1 | grep -E '^\[[0-9]\]|rror|Traceback' | tail -6
flock /work/.gpu.lock timeout 1200 python3 scratch/pp/ctime.py scratch/runs33/exp38.py qkv_gate:16 "('rd', 2, 1, 4, 4, 13511073768457315)" "('rd', 2, 1, 4, 4, 13511073802011747)" 2>&1 | grep -E '^\[[0-9]\]|rror|Traceback' | tail -6
echo "done $(date -u +%T)"
