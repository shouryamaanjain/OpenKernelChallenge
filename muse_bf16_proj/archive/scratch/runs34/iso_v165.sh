#!/bin/bash
cd /work/muse_bf16_proj
run() { flock /work/.gpu.lock timeout 900 python scratch/runs34/one_cand.py "$@" 2>&1 | grep -E 'OK|BAD|rror|Traceback' | tail -3; }
run scratch/runs34/sub_v165.py o 32 "('mq', 4, 1, 4, 2, 4, 1, 132352)"
run scratch/runs34/sub_v165.py o 32 "('mq', 4, 1, 4, 2, 4, 1, 66816)"
run scratch/runs34/sub_v165.py o 32 "('mq', 4, 1, 4, 2, 4, 1, 131328)"
echo ISO_DONE
