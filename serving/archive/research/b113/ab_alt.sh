#!/usr/bin/env bash
# b113 server A/B (run inside rig/gpu_slot.sh): ONE alternation = one server per config, in the given order.
#   bash research/b113/ab_alt.sh ALT CONFIG...      CONFIG in r0 | r1L | r1N | r4L
#     r0  no replica rows                         r1L one row + RIG_LOG_REPLICAS=1 (= b110 r1_rung)
#     r1N one row, no RIG_LOG_REPLICAS            r4L four rows + RIG_LOG_REPLICAS=1
# Same tree / flags / env as research/b110/r0_rung.sh and r1_rung.sh (snap-PL9q12, -e128-real, TP4, layout D at rig
# scale, lending + pull, 60,000-token pool). Per server: a 1-conversation x 1-turn warm-up (12,000-token prompt: JIT
# caches, first lending pass = table fill), then soak rounds (4 conversations x 3 turns x 160 tokens) with seeds
# $SEEDS (same for every config). One result line per server in rig/logs/b113-ab.out; the server log is kept as
# rig/logs/b113-ab-<config>-a<ALT>/.
set -uo pipefail
ALT=$1; shift
cd /home/ubuntu/okc-work/serving/rig
# as research/b110/r0_rung.sh / r1_rung.sh: lazy CUDA module loading (eager costs 2.2 GB per rank; without it R = 4 ran
# out of memory on the card in the pilot alternation, 04:33 UTC)
export RIG_LAZY=1
T=/work/serving/snap-PL9q12
SEEDS=${SEEDS:-"3000 3003"}
RES=logs/b113-ab.out
BASE_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=1024 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1 RIG_LOG_SORTED=1"
for CFG in "$@"; do
  case $CFG in
    r0)  ENVX="$BASE_ENV"; FL=() ;;
    r1L) ENVX="$BASE_ENV RIG_LOG_REPLICAS=1"; FL=(--layernorm-sp-expert-replicas 1) ;;
    r1N) ENVX="$BASE_ENV"; FL=(--layernorm-sp-expert-replicas 1) ;;
    r4L) ENVX="$BASE_ENV RIG_LOG_REPLICAS=1"; FL=(--layernorm-sp-expert-replicas 4) ;;
    *) echo "unknown config $CFG"; exit 2 ;;
  esac
  TAG=-b113-$CFG-a$ALT; N=shape-snap-PL9q12$TAG; O=logs/$N.out; S=logs/$N/server.log
  ./ctl.sh stop > /dev/null 2>&1 || true
  t_start=$(date +%s)
  LOAD_FORMAT=auto TAG=$TAG KEEP=1 MODEL=-e128-real KV=60000 PGM=640 FIRST1=12000 TURNS=1 RUNGS="1" CHUNK=9216 NO_HICACHE=1 \
    RUNG_S=900 EXTRA_ENV="$ENVX" \
    tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 \
    --layernorm-sp-pipeline-pull "${FL[@]}" --cuda-graph-max-bs-decode 16 > $O 2>&1
  ready=$(grep -o 'ready after [0-9]*s' $O | head -1)
  warm=$(grep '^rung' $O | grep -o 'exit [0-9]* after [0-9]*s' | head -1)
  # soak rounds; mark the log position so the decode analysis only sees them
  soak_t=$(date -u "+%F %T")
  rounds=""
  for seed in $SEEDS; do
    t0=$(date +%s)
    timeout 900 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 4 --turns 3 --first-tokens 5000-25000 \
      --turn-tokens 753 --max-tokens 160 --timeout 800 --seed $seed --json /work/serving/rig/logs/$N/load-s$seed.json > logs/$N/load-s$seed.out 2>&1
    rc=$?
    rounds+="s$seed $(( $(date +%s) - t0 ))s$( [[ $rc != 0 ]] && echo "(rc $rc)" ) $(grep -o 'ok=[0-9]* failed=[0-9]*' logs/$N/load-s$seed.out | head -1); "
    [[ $rc == 124 ]] && break
  done
  pre_stop=$(grep -ac "Traceback" $S)
  ./ctl.sh stop > /dev/null 2>&1
  fills=$(grep -ac 'rig: replicas filled' $S)
  dec=$(python3 /home/ubuntu/okc-work/serving/research/b113/decode_intervals.py $S "$soak_t" 2>&1 | tail -1)
  cap=$(grep -a "TP0" $S | grep -ao "Capture [a-z]* [a-z]* CUDA graph end.*elapsed=[0-9.]*" | sed 's/Capture \([a-z]* [a-z]*\) CUDA graph end.*elapsed=/\1 /' | tr '\n' ',')
  pre=$(grep -ac "Traceback" $S)
  echo "$(date -u +%T) alt $ALT $CFG: $ready, warm-up $warm | $rounds| fills $fills, tracebacks before stop $pre_stop | capture s: $cap | $dec" >> $RES
  rm -rf logs/b113-ab-$CFG-a$ALT
  mv logs/$N logs/b113-ab-$CFG-a$ALT
  mv $O logs/b113-ab-$CFG-a$ALT/shape.out
done
