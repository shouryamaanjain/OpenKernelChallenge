#!/bin/bash
# validate sub_v143mxs (= v143mx + unpooler slice CS1 / CS2 twins) and probe_v143mxstl
cd /work/muse_bf16_proj
F=scratch/runs31/sub_v143mxs.py
P=scratch/runs31/probe_v143mxstl.py
echo "== tests"; timeout 900 python /work/harness/run.py /work/muse_bf16_proj $F --no-bench 2>&1 | grep -E "test |FAIL|rror" | tail -12
echo "== candcheck"; timeout 1500 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror|skipped" | tail -20
echo "== nearcheck"; timeout 900 python scratch/pp/nearcheck.py $F unpooler:2 unpooler:3 unpooler:5 unpooler:7 qkv_gate:3 qkv_gate:6 2>&1 | grep -E "FAIL|bad|rror" | tail -16
for s in 7 1234; do echo "== seed $s unpooler,qkv"; WSEED=$s ONLY=unpooler,qkv_gate timeout 900 python scratch/pp/candcheck.py $F 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror" | tail -5; done
echo "== probe tests"; timeout 900 python /work/harness/run.py /work/muse_bf16_proj $P --no-bench 2>&1 | grep -E "test |FAIL|rror|\[tl4\] (qkv_gate|unpooler) m=(1|8) " | cut -c1-260 | tail -16
echo "== probe candcheck"; ONLY=unpooler,qkv_gate timeout 900 python scratch/pp/candcheck.py $P 2>&1 | grep -E "MISMATCH|FAIL|bad|BAD|rror" | tail -5
