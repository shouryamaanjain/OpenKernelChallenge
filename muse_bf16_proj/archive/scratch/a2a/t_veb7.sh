#!/bin/bash
cd /work/muse_bf16_proj
echo "start $(date -u +%T)"
timeout 400 python scratch/a2a/dbg_veb2.py scratch/a2a/sub_veb5.py unpooler:128 "('wqxp', 4, 3, 2, 134623232, 0)" 2>&1 | grep -E 'VEBDBG2|rror' | tail -3
echo "dbg done $(date -u +%T) rc=${PIPESTATUS[0]}"
