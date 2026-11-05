#!/bin/bash
# final validation of tonight's three builds after the MX state-locality change
cd /work/muse_bf16_proj
F=scratch/runs31/sub_v143mxs.py; P=scratch/runs31/probe_v143mxstl.py; E=scratch/runs31/exp_struct.py
echo "== v143mxs tests"; timeout 900 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |FAIL|rror" | tail -10
echo "== v143mxs candcheck"; timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -10
echo "== v143mxs nearcheck"; timeout 900 python scratch/pp/nearcheck.py $F qkv_gate:2 qkv_gate:5 qkv_gate:12 unpooler:3 unpooler:6 pooler:3 o:3 2>&1 | grep -E "FAIL|bad|rror" | tail -8
for s in 7 1234; do echo "== v143mxs seed $s"; WSEED=$s ONLY=qkv_gate,unpooler timeout 900 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror" | tail -4; done
echo "== two-state"; timeout 900 python scratch/runs31/mx_twostate.py $F 2>&1 | grep -E "WRONG|twostate|rror" | tail -5
echo "== forced MX m=1..8"; timeout 900 python scratch/pp/nearcand.py $F qkv_gate:1 "('rd', 1, 1, 16, 1, 288230376160100965)" 1 3 5 8 2>&1 | grep -E "FAIL|bad|rror" | tail -4
timeout 900 python scratch/pp/nearcand.py $F qkv_gate:8 "('rd', 1, 1, 16, 1, 301741449920119525)" 2 6 7 8 2>&1 | grep -E "FAIL|bad|rror" | tail -4
echo "== probe tests"; timeout 900 python /work/harness/run.py /work/muse_bf16_proj $P --no-bench 2>&1 | grep -E "test .*FAIL|rror|\[tl4\] qkv_gate m=1 MX" | cut -c1-200 | tail -6
timeout 900 python /work/harness/run.py /work/muse_bf16_proj $P --no-bench 2>&1 | grep -c "test PASS"
echo "== probe candcheck"; ONLY=qkv_gate,unpooler timeout 900 python scratch/pp/candcheck.py $P 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror" | tail -4
echo "== exp_struct tests"; timeout 900 python /work/harness/run.py /work/muse_bf16_proj $E --no-bench 2>&1 | grep -c "test PASS"
echo "== exp_struct candcheck"; ONLY=pooler,o,qkv_gate,unpooler timeout 1500 python scratch/pp/candcheck.py $E 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror" | tail -4
