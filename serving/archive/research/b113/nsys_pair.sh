#!/usr/bin/env bash
# b113 (inside rig/gpu_slot.sh): kernel-level view of rig decode with and without replica rows. For each config a
# server launched under Nsight Systems (graph nodes traced), the same warm-up as ab_alt.sh (12,000-token prompt: the
# table fill), then a traced decode-heavy load (4 conversations x 1 turn, 3,000-token prompts, 160 output tokens).
#   bash research/b113/nsys_pair.sh r1N r0
set -uo pipefail
cd /home/ubuntu/okc-work/serving/rig
export RIG_LAZY=1
T=/work/serving/snap-PL9q12
BASE_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=1024 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1 RIG_LOG_SORTED=1"
for CFG in "$@"; do
  case $CFG in
    r0)  FL=() ;;
    r1N) FL=(--layernorm-sp-expert-replicas 1) ;;
    r4N) FL=(--layernorm-sp-expert-replicas 4) ;;
    *) echo "unknown $CFG"; exit 2 ;;
  esac
  TAG=-b113-nsys-$CFG; N=shape-snap-PL9q12$TAG; O=logs/$N.out; S=logs/$N/server.log; SES=b113$CFG
  ./ctl.sh stop > /dev/null 2>&1 || true
  RIG_WRAP="nsys launch --session-new=$SES -t cuda,nvtx --cuda-graph-trace=node" \
  LOAD_FORMAT=auto TAG=$TAG KEEP=1 MODEL=-e128-real KV=60000 PGM=640 FIRST1=12000 TURNS=1 RUNGS="1" CHUNK=9216 NO_HICACHE=1 \
    RUNG_S=900 READY_S=1500 EXTRA_ENV="$BASE_ENV" \
    tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 \
    --layernorm-sp-pipeline-pull "${FL[@]}" --cuda-graph-max-bs-decode 16 > $O 2>&1
  docker exec okc-serve nsys start --session=$SES -o /work/serving/rig/logs/$N/trace --force-overwrite=true >> $O 2>&1
  t0=$(date +%s)
  timeout 900 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 4 --turns 1 --first-tokens 3000 \
    --turn-tokens 753 --max-tokens 160 --timeout 800 --seed 4000 > logs/$N/load-traced.out 2>&1
  echo "traced load: exit $? after $(( $(date +%s) - t0 ))s | $(grep 'requests ok' logs/$N/load-traced.out | cut -c1-60)" >> $O
  docker exec okc-serve nsys stop --session=$SES >> $O 2>&1
  docker exec okc-serve nsys export -t sqlite -o /work/serving/rig/logs/$N/trace.sqlite --force-overwrite=true \
    /work/serving/rig/logs/$N/trace.nsys-rep >> $O 2>&1
  ./ctl.sh stop > /dev/null 2>&1
  echo "$(date -u +%T) nsys $CFG: $(grep -o 'ready after [0-9]*s' $O | head -1); $(grep 'traced load' $O); fills $(grep -ac 'replicas filled' $S)" >> logs/b113-ab.out
  rm -rf logs/b113-nsys-$CFG; mv logs/$N logs/b113-nsys-$CFG; mv $O logs/b113-nsys-$CFG/shape.out
done
