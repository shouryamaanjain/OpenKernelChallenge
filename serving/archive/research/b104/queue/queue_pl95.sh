#!/usr/bin/env bash
# Queue 95 (Nov 18, builder b104, piece C proof; run inside rig/gpu_slot.sh): the cross-rank check of the speculative
# sync sites on snap-PL9q12a at TP4, Nov 20 structure at the rig's scale: -e128-real (real-like NVFP4 expert values),
# 9,216-row passes as three 3,072-row parts, lending + pull, two replica rows; decode-heavy conversations (220 tokens a
# turn): rungs of 1 / 4 / 16 users x 8 turns, first turns 12,000 / 2,500, KV 60,000; then fixed prompts (sp_compare:
# 9,000 / 4 x 3,000 / 300 tokens, 128 new) on the same server for the answer comparison between the two modes.
#   queue_pl95.sh all    SGLANG_SPEC_TP_SYNC=all + RIG_SPEC_SYNC_CHECK=1 (rig/shim): ranks 1-3 compare their own value
#                        with rank 0's broadcast at every site, bitwise, and the drafter's proposals by digest
#   queue_pl95.sh dflt   the tree's default ("rng"): no hang, no traceback; answers of the fixed prompts == the all run's
#   queue_pl95.sh ext N  more "all" + check calls, decode only: 16 conversations x 1,000-token answers to 1,000-token
#                        prompts for at most 45 minutes (log dir shape-<tree>-syncext<N>)
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
MODE=${1:?all, dflt or ext}; T=/work/serving/snap-PL9q12a
if [[ $MODE == ext ]]; then
  cd /home/ubuntu/okc-work/serving/rig
  ./ctl.sh stop > /dev/null 2>&1 || true
  export RIG_LAZY=1 LOAD_FORMAT=auto
  TAGN=-syncext${2:-1}; N=shape-$(basename $T)$TAGN; O=logs/$N.out; S=logs/$N/server.log
  TAG=$TAGN KEEP=1 MODEL=-e128-real KV=60000 PGM=640 FIRST1=1000 FIRST4=1000 TURNS=1 RUNGS="16" CHUNK=9216 NO_HICACHE=1 RUNG_S=1200 \
    EXTRA_ENV="SGLANG_SPEC_TP_SYNC=all RIG_SPEC_SYNC_CHECK=1 RIG_LOG_PIPELINE=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024" \
    tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 \
    --layernorm-sp-pipeline-pull --layernorm-sp-expert-replicas 2 > $O 2>&1
  timeout 2700 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 16 --turns 12 --first-tokens 1000 \
    --turn-tokens 200 --max-tokens 1000 --timeout 900 --seed 95 --json /work/serving/rig/logs/$N/load-ext.json > logs/$N/load-ext.out 2>&1
  echo "ext load: exit $? $(grep 'requests ok' logs/$N/load-ext.out | cut -c1-80)" >> $O
  sleep 5; ./ctl.sh stop > /dev/null 2>&1
  last() { grep -ah "rig: spec sync check rank $1:" $S | grep -v MISMATCH | tail -1 | sed 's/^.*check rank [0-9]*: //'; }
  st "pl95 [b104 piece C, ext ${2:-1}] $T 'all' + check, 16 conversations x 1,000-token answers: $(grep -a 'ext load' $O); hung $(grep -c HUNG $O); tracebacks $(grep -ac Traceback $S); per rank (site=checked/mismatching, at the last 500-line): r1 $(last 1) | r2 $(last 2) | r3 $(last 3) | MISMATCH lines $(grep -ac 'spec sync check.*MISMATCH' $S)"
  st "pl95 [b104 ext] done"
  exit 0
fi
T=${2:-/work/serving/snap-PL9q12a}
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1 LOAD_FORMAT=auto
ENVX=""; [[ $MODE == all ]] && ENVX="SGLANG_SPEC_TP_SYNC=all RIG_SPEC_SYNC_CHECK=1"
TAGN=-sync$MODE; N=shape-$(basename $T)$TAGN; O=logs/$N.out
TAG=$TAGN KEEP=1 MODEL=-e128-real KV=60000 PGM=640 FIRST1=12000 FIRST4=2500 TURNS=8 RUNGS="1 4 16" CHUNK=9216 NO_HICACHE=1 RUNG_S=2400 \
  EXTRA_ENV="$ENVX RIG_LOG_PIPELINE=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=1024 RIG_SORT_BF16_BLOCK=2048" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 \
  --layernorm-sp-pipeline-pull --layernorm-sp-expert-replicas 2 > $O 2>&1
S=logs/$N/server.log
if true; then
  timeout 1500 docker exec okc-serve python3 /work/serving/rig/tests/sp_compare.py record /work/serving/rig/logs/$N/fixed.json \
    --lengths 9000,4x3000,300 --new 128 > logs/$N/fixed.out 2>&1
  echo "fixed prompts: exit $?" >> $O
fi
sleep 5
./ctl.sh stop > /dev/null 2>&1
last() { grep -ah "rig: spec sync check rank $1:" $S | grep -v MISMATCH | tail -1 | sed 's/^.*check rank [0-9]*: //'; }
CHK=""
[[ $MODE == all ]] && CHK="per rank (site=checked calls/mismatching calls): r1 $(last 1) | r2 $(last 2) | r3 $(last 3) | MISMATCH lines $(grep -ac 'spec sync check.*MISMATCH' $S) $(grep -a -m1 'MISMATCH' $S | sed 's/^.*rig: //' | cut -c1-200)"
CMP=""
if [[ $MODE == dflt && -f logs/shape-$(basename $T)-syncall/fixed.json ]]; then
  CMP="fixed prompts vs the all run: $(docker exec okc-serve python3 /work/serving/rig/tests/sp_compare.py diff /work/serving/rig/logs/shape-$(basename $T)-syncall/fixed.json /work/serving/rig/logs/$N/fixed.json 2>&1 | tail -4 | tr '\n' ';' | cut -c1-400)"
fi
st "pl95 [b104 piece C, $MODE] $T, -e128-real, 3 x 3,072-row parts, lending + pull, 2 replica rows, rungs 1/4/16 x 8 turns x 220 tokens: $(grep '^rung' $O | sed 's/ (first turn [0-9]*)//' | cut -c1-80 | tr '\n' ';') hung $(grep -c HUNG $O); tracebacks $(grep -ac Traceback $S); exceptions $(grep -ac 'Scheduler hit an exception' $S); verify steps logged (rank 0 decode lines) $(grep -ac 'Decode batch' $S); $(grep -a 'fixed prompts' $O) | $CHK | $CMP | lending: $(grep -ah 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-100)"
st "pl95 [b104 $MODE] done"
