#!/usr/bin/env bash
# GPU checks of the 16-m-tile route-row stage (research/b77/w16/w16.diff on snap-X13), in order; stop at the first
# failure. Single GPU, rig-only; each test script takes the GPU lock itself (moe_bench.hold_gpu_lock), so no flock.
#   B=<tree with w16.diff applied, container path> bash research/b77/w16/gpu_tests.sh
# Writes logs to research/b77/w16/logs/. Takes ~15 min (tree compare ~2, fuzz ~10, memcheck ~1).
set -u
A=/work/serving/snap-X13
B=${B:?set B to the container path of the w16 tree, e.g. /work/serving/wt-w16}
L=/home/ubuntu/okc-work/serving/research/b77/w16/logs; mkdir -p $L
D=/work/serving/research/b77/w16/hid; docker exec okc-serve bash -c "rm -rf $D && mkdir -p $D"
py() { local tree=$1; shift; docker exec -e PYTHONPATH=$tree/python okc-serve bash -c "cd /tmp && python $*"; }
say() { echo "$(date -u +%T) $*" | tee -a $L/summary.txt; }
# 0. the build the JIT makes must be spill-free (ptxas line) and carry the new shared-memory size
docker exec -e PYTHONPATH=$B/python -e SGLANG_JIT_LOG_RESOURCE_USAGE=1 -e SGLANG_JIT_FORCE_RECOMPILE=1 okc-serve bash -c \
  "cd /tmp && python /work/serving/rig/tests/experts_sanitize_cases.py" > $L/0-jit-resources.out 2>&1
say "0 JIT ptxas lines with spill / stack: $(grep -ciE 'spill|stack frame' $L/0-jit-resources.out), of them nonzero: $(grep -cE '[1-9][0-9]* bytes (stack frame|spill)' $L/0-jit-resources.out) (expect 0); $(grep -m1 RESULT $L/0-jit-resources.out)"
# 1. expert op, 29 cases in a fixed order: X13 dump, w16 check. Must be 0 failed, largest row error 0.
py $A /work/serving/rig/tests/experts_tree_compare.py dump $D > $L/1-compare-dump.out 2>&1
py $B /work/serving/rig/tests/experts_tree_compare.py check $D > $L/1-compare-check.out 2>&1
say "1 tree compare: $(grep '^RESULT' $L/1-compare-check.out)"
grep -q "^RESULT: 29 cases, 0 failed, largest row error 0.0e+00" $L/1-compare-check.out || { say "STOP: tree compare"; exit 1; }
# 2. hashed sequence fuzz, 20,000 calls, seed 5 (random / recorded / masked / borrowed / none / one kinds), X13's hashes
py $A /work/serving/rig/tests/experts_sequence_fuzz.py --calls 20000 --seed 5 --hash-out $D/fuzz.txt > $L/2-fuzz-dump.out 2>&1
py $B /work/serving/rig/tests/experts_sequence_fuzz.py --calls 20000 --seed 5 --hash-check $D/fuzz.txt > $L/2-fuzz-check.out 2>&1
say "2 fuzz: $(grep '^RESULT' $L/2-fuzz-check.out | cut -c1-160)"
grep -q "^RESULT: 20000 calls.*20000 outputs bit-identical to the other tree" $L/2-fuzz-check.out || { say "STOP: fuzz"; exit 1; }
# 3. compute-sanitizer memcheck: every pass geometry incl. 20,480-row route-row launches (filled to the last row)
docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$B/python timeout 7200 compute-sanitizer --tool memcheck python /work/serving/rig/tests/experts_sanitize_cases.py" > $L/3-memcheck.out 2>&1
bad=$(grep -cE "Invalid (__global__|__shared__|__local__|global|shared|local)|out of bounds|[Mm]isaligned|ILLEGAL_ADDRESS|unspecified launch failure" $L/3-memcheck.out)
say "3 memcheck: invalid / out-of-bounds lines $bad, $(grep -oE 'ERROR SUMMARY: [0-9]+' $L/3-memcheck.out | tail -1) (20 = the cuGetProcAddress noise), $(grep -m1 '^RESULT' $L/3-memcheck.out)"
[[ $bad == 0 ]] || { say "STOP: memcheck"; exit 1; }
say "identity and memcheck passed: run ab_w16.sh next"
