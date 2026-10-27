#!/bin/bash
# compile outside the GPU lock, then run under the lock with hard timeouts (lock held <= ~250 s)
ARGS="$*"
docker exec okc bash -lc "cd /work/muse_bf16_proj && COMPILE_ONLY=1 timeout -k 10 900 python scratch/agent_m32/wqt.py $ARGS && timeout -k 10 1200 flock -w 900 /work/.gpu.lock timeout -k 10 240 python scratch/agent_m32/wqt.py $ARGS" 2>&1 | grep -v "^$" | tail -40
