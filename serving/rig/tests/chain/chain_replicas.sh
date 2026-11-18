#!/usr/bin/env bash
# Add-on validation of decode expert replicas for a tree that has them (after its own chain, which runs with the
# flag off):  chain_replicas.sh TREE NAME [FLAGS_BOTH]
#   R1  kernel: tests/experts_replica_check.py (8 simulated ranks, all token builds, bit-identical to the hand-applied moves)
#   R2  4 ranks, real-like weights, same tree off / 2 rows: first tapped layer of the verify steps within rounding,
#       prefill dumps bit-identical; both NEGATIVE CONTROLS must fail
#   R3  the same with 4 rows (no controls)
#   R4  sign-scale model (-e128-reals): 2 rows, and the wrong-scale NEGATIVE CONTROL must fail
#   R5  4-rank multi-turn soak with 2 rows: no failed request, every layer filled once per rank with one hash
set -uo pipefail
T=$1; N=$2; export FLAGS_BOTH="${3:---layernorm-sp-lend-experts}"
cd /home/ubuntu/okc-work/serving/rig
L=logs/chain-$N-rep; B=$(basename $T)
say() { echo ">>> $1 $2  $3" | tee -a $L.summary; }
: > $L.summary
echo "replica chain $N: tree $T, flags of both sides: $FLAGS_BOTH, started $(date -u +%T)"
./ctl.sh stop > /dev/null 2>&1 || true
docker exec -e PYTHONPATH=$T/python okc-serve bash -c "cd /tmp && python /work/serving/rig/tests/experts_replica_check.py --cases 48" > $L-r1.out 2>&1
grep -q "^RESULT: 96 steps, 0 failed" $L-r1.out && say R1-kernel PASS "$(grep '^RESULT' $L-r1.out | cut -c1-160)" || say R1-kernel FAIL "$(tail -1 $L-r1.out | cut -c1-200)"
tests/replica_real_pair.sh $T 2 -e128-real > $L-r2.out 2>&1
v() { grep -n "^=== \|first differing slice\|no slice differs" $1 | tr '\n' ' ' | cut -c1-600; }
b=$(awk '/^=== a\/b/,/^=== c/' $L-r2.out | grep -c "first differing slice: within"); c=$(awk '/^=== c/,/^=== d/' $L-r2.out | grep -c "first differing slice: ABOVE")
d=$(awk '/^=== d/,0' $L-r2.out | grep -c "first differing slice: ABOVE")
pre=$(awk '/^=== a\/b/,/^=== c/' $L-r2.out | grep -c "^\(hs\|aux\)-.*rel L2 0.00e+00  worst row 0.00e+00"); tot=$(awk '/^=== a\/b/,/^=== c/' $L-r2.out | grep -c "^\(hs\|aux\)-")
[[ $b == 1 && $pre == $tot && $tot -gt 0 ]] && say R2-pair PASS "2 rows: first tapped layer within rounding; prefill dumps bit-identical $pre of $tot" || say R2-pair FAIL "b=$b prefill $pre of $tot: $(v $L-r2.out)"
[[ $c == 1 ]] && say R2-control-rows PASS "empty replica rows on rank 1 are caught" || say R2-control-rows FAIL "the control passed: the test is blind"
[[ $d == 1 ]] && say R2-control-table PASS "an empty table on rank 1 is caught" || say R2-control-table FAIL "the control passed: the test is blind"
ONLY=b tests/replica_real_pair.sh $T 4 -e128-real > $L-r3.out 2>&1
[[ $(grep -c "first differing slice: within" $L-r3.out) == 1 ]] && say R3-pair4 PASS "4 rows: first tapped layer within rounding" || say R3-pair4 FAIL "$(v $L-r3.out)"
tests/replica_real_pair.sh $T 2 -e128-reals > $L-r4.out 2>&1
b=$(awk '/^=== a\/b/,/^=== c/' $L-r4.out | grep -c "first differing slice: within"); e=$(awk '/^=== e/,0' $L-r4.out | grep -c "first differing slice: ABOVE")
[[ $b == 1 ]] && say R4-scales PASS "sign-scale model, 2 rows: within rounding" || say R4-scales FAIL "$(v $L-r4.out)"
[[ $e == 1 ]] && say R4-control-scale PASS "a replica on another expert's scale is caught" || say R4-control-scale FAIL "the control passed"
CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=2048 MAX_TOTAL_TOKENS=360000 TAG=-rep$N EXTRA_ENV="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LOG_REPLICAS=1" \
  FLAGS="--enable-layernorm-sp --min-free-slots-delay 12 --layernorm-sp-min-tokens 1024 $FLAGS_BOTH --layernorm-sp-expert-replicas 2 --cuda-graph-max-bs-decode 16" \
  tests/run_verify_attn.sh 4 $T -e128h64 16 3 20000 > $L-r5.out 2>&1
S=logs/vattn-tp4-e128h64-rep$N/server.log
fills=$(grep -c "rig: replicas filled" $S); hashes=$(grep -o "rig: replicas filled: rank [0-9]* entries [0-9]* hash [0-9a-f]*" $S | awk '{print $NF}' | sort | uniq -c | awk '$1 != 4' | wc -l)
grep -q "requests ok=48 failed=0" $L-r5.out && [[ $fills == 20 && $hashes == 0 ]] && say R5-soak PASS "48 / 48 requests, $fills fills, every table hash on all 4 ranks" \
  || say R5-soak FAIL "$(grep 'requests ok' $L-r5.out | cut -c1-80) fills=$fills odd-hashes=$hashes tracebacks=$(grep -c Traceback $S)"
./ctl.sh stop > /dev/null 2>&1 || true
echo "REPLICA CHAIN $N: $(grep -c ' PASS ' $L.summary) pass, $(grep -c ' FAIL ' $L.summary) fail, done $(date -u +%T)" | tee -a $L.summary
