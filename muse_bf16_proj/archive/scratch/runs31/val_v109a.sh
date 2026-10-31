#!/bin/bash
cd /work/muse_bf16_proj
F=scratch/runs31/sub_v109a.py
echo "== tests"; timeout 1500 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |prepare|FAIL|rror|\[tune\] (pooler|qkv_gate) m=(1|8|128):" | cut -c1-700 | tail -20
echo "== candcheck"; ONLY=pooler,qkv_gate,o,unpooler timeout 2400 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped|wqxp" | tail -20
