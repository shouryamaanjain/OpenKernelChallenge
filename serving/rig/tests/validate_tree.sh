#!/usr/bin/env bash
# Server-level validation of a frozen tree, sequential (each step holds the rig); functional results only: timings
# of the multi-rank steps are not comparable across runs (time-sliced ranks).
#   validate_tree.sh NAME      tree = serving/snap-NAME, outputs rig/logs/*-vNAME.out, marker rig/logs/validate-NAME.done
# Steps: tree pair against wt-next at TP1 (greedy tokens must match), single-rank smoke with 20K prompts, rebalancer
# equivalence at 4 ranks with SP in graphs, 4-rank soak with SP in graphs and the slot threshold, memcheck.
cd /home/ubuntu/okc-work/serving/rig
N=$1; T=/work/serving/snap-$N
rm -f logs/validate-$N.done
TAG=-v$N tests/run_tree_pair.sh 1 -rank32 /work/serving/wt-next $T 300,1300,6000,4x800,20000 96 > logs/pair-v$N.out 2>&1
TAG=-v$N tests/run_verify_attn.sh 1 $T -rank32 6 3 20000 > logs/smoke-v$N.out 2>&1
FLAGS="--enable-layernorm-sp" CHUNK=8192 PGM=8192 TAG=-v$N tests/run_eplb.sh 4 $T -e128-real > logs/eplb-v$N.out 2>&1
CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=8192 MAX_TOTAL_TOKENS=200000 TAG=-v$N \
  FLAGS="--enable-layernorm-sp --min-free-slots-delay 12 --layernorm-sp-min-tokens 1024" \
  tests/run_verify_attn.sh 4 $T -e128h64 16 3 9000 > logs/soak-v$N.out 2>&1
docker exec okc-serve bash -c "cd /tmp && PYTHONPATH=$T/python compute-sanitizer --tool memcheck python /work/serving/rig/tests/experts_sanitize_cases.py" > logs/memcheck-v$N.out 2>&1
echo "VALIDATE $N done $(date -u +%T)" > logs/validate-$N.done
echo "== pair"; tail -3 logs/pair-v$N.out | cut -c1-150
echo "== smoke"; grep -h "turn 0\|tracebacks" logs/smoke-v$N.out | cut -c1-200
echo "== eplb"; grep -h "RESULT\|PASS\|FAIL" logs/eplb-v$N.out | tail -3
echo "== soak"; grep -h "requests ok" logs/vattn-tp4-e128h64-v$N/load.out | cut -c1-60; grep -h "tracebacks" logs/soak-v$N.out
echo "== memcheck"; grep -c "finite True" logs/memcheck-v$N.out; grep -h "ERROR SUMMARY" logs/memcheck-v$N.out; grep -c "Invalid\|out of bounds" logs/memcheck-v$N.out
cat logs/validate-$N.done
