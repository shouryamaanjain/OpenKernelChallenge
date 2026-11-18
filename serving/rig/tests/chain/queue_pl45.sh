#!/usr/bin/env bash
# Queue 45 (after pl42, before pl44): the Nov 19 audit's R2 / R3 (research/b90/AUDIT-PL9q-nov19.md): replica rows
# inside three-part passes were soaked (pl35-1, pl36-3) but their answers never compared, and a pass whose last part
# is the longest a part can be (part + minimum - 1 rows) never ran.
#   1. snap-PL9q1 on both sides, three staggered 2,732-row parts per 8,196-row pass, lending forced + pull, real-like
#      weights; side b adds two decode replica rows. Prompts: 8,196 (three equal parts), 7,511 (2,732 + 4,779, the
#      longest part), 12,400, 4 x 900, 300; 48 greedy tokens each (verify steps run with the replica rows on b).
#      Expected: hidden states and taps bit-identical, greedy 48 / 48, max |dlogprob| 0.
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9q1; D=/work/serving/rig/hid
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl42 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
cmp() { docker exec okc-serve python3 /work/serving/rig/tests/cmp_prefix.py $D/$1-a $D/$1-b 2>&1 | tr '\n' ';' | cut -c1-520; }
env MAX_TOTAL_TOKENS=40000 RIG_SHARE_EXPERTS=0 LOAD_FORMAT=auto TOL=1e9 CHUNK=8196 PGM=640 TAG=-rep \
  EXTRA_ENV_BOTH="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 RIG_RS_SUM=1 RIG_LOG_PIPELINE=1 RIG_MIN_PART_TOKENS=2048" \
  EXTRA_ENV_MORE="RIG_LOG_REPLICAS=1" \
  FLAGS_MORE="--layernorm-sp-lend-experts --max-prefill-tokens 8196 --layernorm-sp-pipeline-part-tokens 2732 --layernorm-sp-pipeline-pull" \
  FLAGS_MORE_B="--layernorm-sp-expert-replicas 2" \
  tests/run_sp_tree_pair.sh 4 -e128-real $T $T 8196,7511,12400,4x900,300 48 > logs/rep.out 2>&1
S=logs/sppair-tp4-e128-real-rep/server-b.log
st "pl45-1 PL9q1 three parts, without against with two replica rows (real-like weights, forced lending + pull; bit-identical expected): $(cmp sppair-tp4-e128-real-rep) | $(grep -E 'greedy prefix|dlogprob|^PASS|^FAIL' logs/rep.out | tr '\n' ';' | cut -c1-400) | replica log lines b $(grep -c -i 'rig: replica' $S); pipelined-pass lines b $(grep -c 'rig: pipelined pass' $S); exceptions b $(grep -c 'Scheduler hit an exception' $S), OOM b $(grep -c OutOfMemory $S); $(tail -1 logs/rep.out | cut -c1-40)"
./ctl.sh stop > /dev/null 2>&1
st "queue pl45 done"
