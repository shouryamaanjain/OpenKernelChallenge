#!/usr/bin/env bash
# Pipelined SP passes, queue 16 (after pl10): ONE queue on snap-PL10a, which contains every change since PL7b
# (in-place partial sums + outboxes sized for the o_proj partial = PL8b; staggered start for more than two parts =
# PL9a; every eager SP exchange over CUDA IPC, also of whole passes = PL10a). It replaces queues pl12-pl15, most
# decision-relevant steps first. 4 ranks, lazy loading. Side a of every pair runs WITHOUT the pull flag (NCCL
# collectives) and both sides with RIG_RS_SUM=1 (collective reduce-scatters summed in rank order): bit-identical expected.
#   1. whole passes pulled, dummy: 8,192-row chunks on both sides (side b: parts of 8,192, so no pass is cut)
#   2. pipelined two-part passes + whole passes, dummy: 20,000-row prompts against 8,192-row chunks
#   3. four staggered 4,096-row parts in 16,384-row passes, dummy (incl. passes of two sequences)
#   4. four staggered 2,048-row parts, real-like weights + lending, exact sum check (shim RIG_MIN_PART_TOKENS=2048)
#   5. whole passes pulled, real-like weights + lending: 2,048-row chunks on both sides
#   6. judge shape: lending + 4 replica rows + pull; 16,384-row passes in two parts, every other SP pass pulled whole
#   7. three parts with a remainder (20,500 = 8,192 + 8,192 + 4,116), dummy
#   8. judge shape, no lending: a 30,000-token first turn as ONE pass of staggered parts
#   9. the replica chain (kernel check, real-weights pairs with both negative controls, sign-scale model, soak)
#  10. negative control: side b = snap-PL7b (o_proj through NCCL) without RIG_RS_SUM against step 2's side a: must differ
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL10a; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl10 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
cmp() { docker exec okc-serve python3 /work/serving/rig/tests/cmp_prefix.py $D/$1-a $D/${2:-$1}-b 2>&1 | tr '\n' ';' | cut -c1-420; }
facts() { grep -h "rig: pipelined pass\|rig: pipeline sum check\|rig: RIG_RS_SUM\|exchanges over CUDA IPC outside\|SP pipeline" logs/$1/server-b.log | sed 's/.*rig: //; s/.*\] SP pipeline/SP pipeline/' | sort | uniq -c | sort -rn | head -${2:-5} | tr '\n' ';' | cut -c1-560; }
greedy() { grep 'greedy prefix' logs/$1.out | sed 's/.*greedy prefix: //' | cut -c1-6 | tr '\n' ' '; }
bad() { echo "exceptions b $(grep -c 'Scheduler hit an exception' logs/$1/server-b.log), OOM b $(grep -c OutOfMemory logs/$1/server-b.log), gathers differing $(grep -c DIFFERS logs/$1/server-b.log), refused splits $(grep -c 'pass not split' logs/$1/server-b.log)"; }
DUMMY="PGM=640 MAX_TOTAL_TOKENS=70000 TOL=1e9"
REAL="MAX_TOTAL_TOKENS=30000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=2048 PGM=640"
LEND="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_RS_SUM=1"

env $DUMMY TAG=-q1 CHUNK=8192 EXTRA_ENV_BOTH="RIG_RS_SUM=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1 RIG_PIPELINE_CHECK_SUM=1" FLAGS_MORE="--max-prefill-tokens 8192" \
  FLAGS_MORE_B="--layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,2x16500,6000,3x3000 24 > logs/q1.out 2>&1
st "pl16-1 PL10a whole passes pulled (no pass cut), dummy (bit-identical expected): $(cmp sppair-tp4-e128h64-q1) | $(facts sppair-tp4-e128h64-q1) | greedy $(greedy q1)| $(bad sppair-tp4-e128h64-q1)"
env $DUMMY TAG=-q2 CHUNK=8192 EXTRA_ENV_BOTH="RIG_RS_SUM=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1 RIG_PIPELINE_CHECK_SUM=1" FLAGS_MORE="--max-prefill-tokens 8192" \
  FLAGS_MORE_B="--chunked-prefill-size 16384 --max-prefill-tokens 16384 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 20000,2x16384,20000 24 > logs/q2.out 2>&1
st "pl16-2 PL10a two-part passes + whole passes, every exchange pulled, dummy (bit-identical expected): $(cmp sppair-tp4-e128h64-q2) | $(facts sppair-tp4-e128h64-q2) | greedy $(greedy q2)| $(bad sppair-tp4-e128h64-q2)"
env $DUMMY TAG=-q3 CHUNK=4096 EXTRA_ENV_BOTH="RIG_RS_SUM=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1 RIG_PIPELINE_CHECK_SUM=1" FLAGS_MORE="--max-prefill-tokens 4096" \
  FLAGS_MORE_B="--chunked-prefill-size 16384 --max-prefill-tokens 16384 --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 16500,2x16500,33000 24 > logs/q3.out 2>&1
st "pl16-3 PL10a FOUR staggered parts, dummy (bit-identical expected): $(cmp sppair-tp4-e128h64-q3) | $(facts sppair-tp4-e128h64-q3) | greedy $(greedy q3)| $(bad sppair-tp4-e128h64-q3)"
env $REAL TAG=-q4 EXTRA_ENV_BOTH="$LEND" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1 RIG_PIPELINE_CHECK_SUM=1 RIG_MIN_PART_TOKENS=2048" FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 2048" \
  FLAGS_MORE_B="--chunked-prefill-size 8192 --max-prefill-tokens 8192 --layernorm-sp-pipeline-part-tokens 2048 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,16500 24 > logs/q4.out 2>&1
L=logs/sppair-tp4-e128-real-q4/server-b.log
st "pl16-4 PL10a four staggered parts, real-like weights + lending (bit-identical expected): $(cmp sppair-tp4-e128-real-q4) | sum-check lines $(grep -c 'rig: pipeline sum check' $L), with a difference $(grep 'rig: pipeline sum check' $L | grep -vc ': 0 of'); $(facts sppair-tp4-e128-real-q4 4) | lending b $(grep -h 'rig: expert lending' $L | tail -1 | sed 's/.*rig: //' | cut -c1-70) | greedy $(greedy q4)| $(bad sppair-tp4-e128-real-q4)"
env $REAL TAG=-q5 EXTRA_ENV_BOTH="$LEND" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1 RIG_PIPELINE_CHECK=1 RIG_PIPELINE_CHECK_SUM=1" FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 2048" \
  FLAGS_MORE_B="--layernorm-sp-pipeline-part-tokens 2048 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8300,16500 24 > logs/q5.out 2>&1
L=logs/sppair-tp4-e128-real-q5/server-b.log
st "pl16-5 PL10a whole passes pulled, real-like weights + lending (bit-identical expected): $(cmp sppair-tp4-e128-real-q5) | sum-check lines $(grep -c 'rig: pipeline sum check' $L), with a difference $(grep 'rig: pipeline sum check' $L | grep -vc ': 0 of'); $(facts sppair-tp4-e128-real-q5 4) | lending b $(grep -h 'rig: expert lending' $L | tail -1 | sed 's/.*rig: //' | cut -c1-70) | greedy $(greedy q5)| $(bad sppair-tp4-e128-real-q5)"
TAG=-q6 KV=95000 PGM=640 FIRST4=10000 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --layernorm-sp-expert-replicas 4 \
  --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL10a-q6.out 2>&1
st "pl16-6 PL10a judge shape (lending + 4 replica rows + pull; two parts, other SP passes pulled whole): $(grep -c 'failed=0' logs/shape-PL10a-q6.out) of 2 rungs clean; $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL10a-q6.out | sed 's/.*| //'); exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL10a-q6/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL10a-q6/server.log); fills $(grep -c 'rig: replicas filled' logs/shape-snap-PL10a-q6/server.log); $(grep -h 'rig: pipelined pass\|outside pipelined' logs/shape-snap-PL10a-q6/server.log | sed 's/.*rig: //' | sort | uniq -c | sort -rn | head -3 | tr '\n' ';' | cut -c1-260) $(grep 'rung' logs/shape-PL10a-q6.out | cut -c1-100 | tr '\n' ';')"
env $DUMMY TAG=-q7 CHUNK=8192 MAX_TOTAL_TOKENS=50000 EXTRA_ENV_BOTH="RIG_RS_SUM=1" EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1" FLAGS_MORE="--max-prefill-tokens 8192" \
  FLAGS_MORE_B="--chunked-prefill-size 32768 --max-prefill-tokens 32768 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 20500,20500 24 > logs/q7.out 2>&1
st "pl16-7 PL10a three staggered parts with a remainder (bit-identical expected): $(cmp sppair-tp4-e128h64-q7) | $(facts sppair-tp4-e128h64-q7) | greedy $(greedy q7)| $(bad sppair-tp4-e128h64-q7)"
TAG=-q8 RUNGS="1 4" FIRST1=30000 FIRST4=6000 TURNS=6 KV=50000 PGM=640 CHUNK=65536 EXTRA_ENV="RIG_LOG_PIPELINE=1" tests/judge_shape_repro.sh $T \
  --max-prefill-tokens 65536 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/shape-PL10a-q8.out 2>&1
st "pl16-8 PL10a judge shape, no lending, whole first turns as one pass of staggered parts: $(grep -c 'failed=0' logs/shape-PL10a-q8.out) of 2 rungs clean; $(grep -m1 'GPU MiB per rank at ready' logs/shape-PL10a-q8.out | sed 's/.*| //'); exceptions $(grep -c 'Scheduler hit an exception' logs/shape-snap-PL10a-q8/server.log); OOM $(grep -c OutOfMemory logs/shape-snap-PL10a-q8/server.log); $(grep -h 'rig: pipelined pass' logs/shape-snap-PL10a-q8/server.log | sed 's/.*rig: //' | sort | uniq -c | sort -rn | head -2 | tr '\n' ';' | cut -c1-200) $(grep 'rung\|prefill batch sizes' logs/shape-PL10a-q8.out | cut -c1-140 | tr '\n' ';')"
tests/chain/chain_replicas.sh $T PL10a "--layernorm-sp-lend-experts" > logs/chain-PL10a-rep.out 2>&1
st "pl16-9 PL10a replica chain exit $?: $(grep -c ' PASS ' logs/chain-PL10a-rep.summary) PASS, $(grep -c ' FAIL ' logs/chain-PL10a-rep.summary) FAIL; $(grep ' FAIL ' logs/chain-PL10a-rep.summary | cut -c1-200 | tr '\n' ';')"
env $DUMMY TAG=-q10 REUSE_A=-q2 CHUNK=8192 EXTRA_ENV_MORE="RIG_LOG_PIPELINE=1" FLAGS_MORE="--max-prefill-tokens 8192" \
  FLAGS_MORE_B="--chunked-prefill-size 16384 --max-prefill-tokens 16384 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T /work/serving/snap-PL7b 20000,2x16384,20000 24 > logs/q10.out 2>&1
st "pl16-10 negative control (side b = snap-PL7b, o_proj through NCCL in its own order; a DIFFERENCE is expected): $(cmp sppair-tp4-e128h64-q2 sppair-tp4-e128h64-q10 | cut -c1-300) | $(bad sppair-tp4-e128h64-q10)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl16 done"
