#!/bin/bash
cd /work/muse_bf16_proj
run() { flock /work/.gpu.lock timeout 900 python scratch/runs34/one_cand.py "$@" 2>&1 | grep -E 'OK|BAD|rror|Traceback|Killed' | tail -3; }
run scratch/runs34/exp53.py qkv_gate 128 "('dg', 128, 80, 4, 21103)"
run scratch/runs34/exp53.py qkv_gate 128 "('dg', 128, 80, 4, 21102)"
run scratch/runs34/sub_v168.py qkv_gate 128 "('dg', 128, 80, 4, 21102)"
run scratch/runs34/sub_v168.py qkv_gate 128 "('dg', 128, 80, 4, 21103)"
echo ISO_DONE
