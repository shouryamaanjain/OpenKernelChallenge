#!/usr/bin/env bash
# Rig queue of Nov 16, fourteenth version: 32,768-row prefill passes on CE5 (flags only on the judge:
# --chunked-prefill-size 32768 --max-prefill-tokens 32768). Runs after queue m.
#   1. function: 4 ranks, dummy, lending + replicated o_proj + the pull flag, prompts of 34,000 and 40,000 tokens with 16,384-row
#      chunks (side a) and with 32,768-row chunks (side b): the greedy continuations must agree (the hidden dumps
#      are per forward, so only the last forward of a prompt lines up; TOL is left wide)
#   2. judge twin, SP without lending, a 40,000-token prompt in 16,384-row passes and in one 32,768-row pass:
#      GPU time per layer and per row of each interval (compute side of the larger pass; the links are not here)
cd /home/ubuntu/okc-work/serving/rig
N=CE5; T=/work/serving/snap-$N
st() { echo "$1 $(date -u +%T)" >> logs/chain-np.status; }
until grep -q "queue m done" logs/chain-np.status 2> /dev/null; do sleep 30; done
./ctl.sh stop > /dev/null 2>&1 || true
st "queue n started on $N (32,768-row passes)"
# Lazy CUDA module loading (eager costs 8.8 GB of the one card at 4 ranks) and no replica rows (decode only; the
# rungs of queue m carry them): the 32,768-row transients need the room.
export RIG_LAZY=1
STACK="--layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj --layernorm-sp-pull-gather 1"
MAX_TOTAL_TOKENS=50000 EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LOG_OPROJ=1 RIG_LOG_PULL=1" TAG=-c32$N CHUNK=16384 PGM=640 TOL=1e9 \
  FLAGS_MORE="$STACK" FLAGS_MORE_B="--chunked-prefill-size 32768 --max-prefill-tokens 32768" \
  tests/run_sp_tree_pair.sh 4 -e128h64 $T $T 34000,40000 24 > logs/chunk32-$N.out 2>&1
st "32K-row passes, function (16K vs 32K chunks, full flag set): $(grep -v "^n=\|^batch " logs/chunk32-$N.out | tail -3 | cut -c1-120 | tr '\n' ';') tracebacks b $(grep -c Traceback logs/sppair-tp4-e128h64-c32$N/server-b.log); largest forward b $(grep -o 'new-token: [0-9]*' logs/sppair-tp4-e128h64-c32$N/server-b.log | sort -t: -k2 -n | tail -1)"
PROMPTS="20000 40000" KV=70000 NSYS=1 WRAP="nsys launch --session-new=twin -t cuda,nvtx" tests/twin_run.sh $T ce5-c16 --enable-layernorm-sp > logs/twin-ce5-c16.out 2>&1
PROMPTS="20000 40000" KV=70000 CHUNK=32768 NSYS=1 WRAP="nsys launch --session-new=twin -t cuda,nvtx" tests/twin_run.sh $T ce5-c32 --enable-layernorm-sp --max-prefill-tokens 32768 > logs/twin-ce5-c32.out 2>&1
st "twin pair (16K / 32K passes of a 40K prompt) exit $?"
st "queue n done"
