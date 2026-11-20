#!/usr/bin/env bash
# b118 A/A/B slot (main thread, Nov 19): one paged-real server with the candidate tree, lookup ON, radix cache ON
# (shared prompt KV), per-verify-step dump; the driver decodes each prompt several times, lookup vetoed (W, A: a
# stop string that never matches) or active (B). Run through rig/gpu_slot.sh.
#   bash research/b118/aab.sh [TURNS] [SEQ] [TAG]
set -uo pipefail
SERV=/home/ubuntu/okc-work/serving
TURNS=${1:-t00204/004,t00209/012}
SEQ=${2:-W,A,B,A,B}
TAG=${3:-aab}
TREE_C=${TREE_C:-/work/serving/research/b119/tree-cand/python}
OUT=$SERV/research/b130/$TAG
OUTC=/work/serving/research/b130/$TAG
BUDGET=${BUDGET:-3600}
t0=$(date +%s); deadline=$((t0 + BUDGET))
mkdir -p $OUT
LOG=$OUT/slot-$(date -u +%H%M).log
exec >> $LOG 2>&1
echo "=== $(date -u +%FT%TZ) b118 aab slot: turns $TURNS seq $SEQ tree $TREE_C"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if (( used > 2000 )); then echo "GPU not free (${used} MiB)"; exit 1; fi
slog=/work/serving/research/b130/$TAG/server-$(date -u +%H%M).log
TREE=$TREE_C LOOKUP=${LOOKUP:-1} RADIX=${RADIX:-1} LOG=$slog EXTRA_ENV="RIG_DUMP_ACCEPT=$OUTC/steps.jsonl ${MORE_ENV:-}" \
  DRAFT_TOKENS=${DRAFT_TOKENS:-8} bash $SERV/research/b130/spec_launch_n.sh
sleep 20
bash $SERV/rig/real/ctl.sh wait 30130 900 || { echo "server did not come up"; tail -30 ${slog/#\/work/\/home\/ubuntu\/okc-work}; bash $SERV/rig/real/ctl.sh stop; exit 1; }
echo "server up at +$(( $(date +%s) - t0 ))s"
docker exec okc-real python -I /work/serving/research/b118/aab.py --out $OUTC --turns "$TURNS" --seq "$SEQ" \
  --deadline $((deadline - 40)) ${MAX_NEW:+--max-new $MAX_NEW} 2>&1 | grep --line-buffered -v "transformers\]"
echo "driver exit ${PIPESTATUS[0]}"
grep -c "Traceback" ${slog/#\/work/\/home\/ubuntu\/okc-work} | sed 's/^/tracebacks in the server log: /'
bash $SERV/rig/real/ctl.sh stop
echo "=== $(date -u +%FT%TZ) b118 aab slot done after $(( $(date +%s) - t0 ))s"
exit 0
