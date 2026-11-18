#!/usr/bin/env bash
# Rig queue of Nov 16, fifth version: takes over from queue_nov16c.sh once V7's chain is done. Order: 16-user-shaped
# rungs on V7 (the Nov 17 candidate) and on snap-U1 (the tree that hung on the judge); then X7 = V7 + decode replicas
# (the Nov 18 candidate): its replica chain, the call-sequence fuzzer with replica tables, the judge-shaped rungs with
# 4 replica rows; then W5's rungs and chain.
cd /home/ubuntu/okc-work/serving/rig
until grep -q "^chain V7 exit" logs/chain-np.status; do sleep 30; done
prev=$(pgrep -f "tests/chain/queue_nov16[c]\.sh")
[[ -n $prev ]] && kill $prev
sleep 1
pkill -f "tests/[j]udge_shape_repro.sh"; pkill -f "chain/[c]hain_W3.sh"; pkill -f "[r]un_sp_tree_pair"
sleep 1
./ctl.sh stop > /dev/null 2>&1
BASEF="--flag swa-full-tokens-ratio=0.15 --flag hicache-size=80 --flag enable-layernorm-sp --flag cuda-graph-max-bs-prefill=2048 --flag min-free-slots-delay=12"
UF="$BASEF --flag mem-fraction-static=0.78 --flag layernorm-sp-lend-experts --flag layernorm-sp-replicate-o-proj"
st() { echo "$1 $(date -u +%T)" >> logs/chain-np.status; }
# 16 conversations of 8 turns, first turn 6,000 tokens: 16 x 12,800 tokens against a 130K pool (evictions on purpose).
TAG=-c16 RUNGS=16 FIRST4=6000 TURNS=8 KV=130000 tests/judge_shape_repro.sh /work/serving/snap-V7 --layernorm-sp-lend-experts > logs/shape16-V7.out 2>&1
st "shape16 V7 done: $(grep 'rung 16' logs/shape16-V7.out | cut -c1-110)"
TAG=-c16 RUNGS=16 FIRST4=6000 TURNS=8 KV=130000 tests/judge_shape_repro.sh /work/serving/snap-U1 --layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj > logs/shape16-U1.out 2>&1
st "shape16 U1 done: $(grep 'rung 16' logs/shape16-U1.out | cut -c1-110)"
tests/chain/chain_replicas.sh /work/serving/snap-X7 X7 "--layernorm-sp-lend-experts" > logs/chain-X7-rep.out 2>&1
st "replica chain X7 exit $?: $(tail -1 logs/chain-X7-rep.summary | cut -c1-80)"
docker exec -e PYTHONPATH=/work/serving/snap-X7/python okc-serve bash -c "cd /tmp && python /work/serving/rig/tests/experts_sequence_fuzz.py --minutes 10 --seed 3" > logs/seqfuzz-X7.out 2>&1
st "fuzz X7: $(tail -1 logs/seqfuzz-X7.out | cut -c1-110)"
TAG=-rep4 KV=130000 FIRST4=24000 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh /work/serving/snap-X7 --layernorm-sp-lend-experts --layernorm-sp-expert-replicas 4 > logs/shape-X7.out 2>&1
st "shape X7 (4 replica rows) done: $(grep -c 'failed=0' logs/shape-X7.out) of 2 rungs clean"
TAG=-c16rep4 RUNGS=16 FIRST4=6000 TURNS=8 KV=130000 EXTRA_ENV="RIG_LOG_REPLICAS=1" tests/judge_shape_repro.sh /work/serving/snap-X7 --layernorm-sp-lend-experts --layernorm-sp-expert-replicas 4 > logs/shape16-X7.out 2>&1
st "shape16 X7 done: $(grep 'rung 16' logs/shape16-X7.out | cut -c1-110)"
NAME=X7 FLAGSET="$BASEF --flag mem-fraction-static=0.73 --flag layernorm-sp-lend-experts" tests/chain/chain_V5.sh /work/serving/snap-X7 > logs/chain-X7.out 2>&1
st "chain X7 (flag off, kernel steps included) exit $?"
KV=110000 FIRST4=20000 tests/judge_shape_repro.sh /work/serving/snap-W5 --layernorm-sp-lend-experts --layernorm-sp-replicate-o-proj > logs/shape-W5.out 2>&1
st "shape W5 done: $(grep -c 'failed=0' logs/shape-W5.out) of 2 rungs clean"
NAME=W5 SKIP_KERNEL=1 FLAGSET="$UF" tests/chain/chain_W3.sh /work/serving/snap-W5 > logs/chain-W5.out 2>&1
st "chain W5 exit $?"
