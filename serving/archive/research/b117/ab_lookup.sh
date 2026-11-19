#!/usr/bin/env bash
# b117: real-model A/B of a DFLASH drafting change on the paged recording rig (run it through rig/gpu_slot.sh).
#   research/b117/ab_lookup.sh TREE [PLAN]
#     TREE  a checkout (host path, absolute or relative to serving/; its python/ dir is used), or "stock"
#     PLAN  space-separated phases MODE:TURN,TURN,...  with MODE on|off = SGLANG_OPT_DFLASH_LOOKUP 1|0
#           default: "on:<4 turns>"  (see DEFAULT_PLAN below; later calls resume, turns already logged are skipped)
#   env: BUDGET 2100 (s, whole slot)  TAG (result dir name, default ab-<tree basename>)  + research/b117/spec/launch.sh env
# Results: research/b117/<TAG>/{on,off}.jsonl (one line per turn) and research/b117/<TAG>/report.md (ab_report.py).
# Each phase starts the paged server with DFLASH from TREE (~4 min), replays fresh1 prompts (exact token ids,
# greedy, 220 tokens), and stops the server; a turn is only started if it can finish inside the budget.
set -uo pipefail
TREE_IN=${1:?TREE}
SERV=/home/ubuntu/okc-work/serving
# slot A (default): 4 lookup-on turns, one per conversation. Slot B: "on:t00239/010,t00204/005,t00209/013,t00218/011".
# Slot C (control): "off:t00204/004,t00209/012,t00222/008". (fresh1 turn t00222/009 is spare.)
DEFAULT_PLAN="on:t00204/004,t00209/012,t00222/008,t00218/010"
PLAN=${2:-$DEFAULT_PLAN}
BUDGET=${BUDGET:-2100}
t0=$(date +%s); deadline=$((t0 + BUDGET))
if [[ $TREE_IN == stock ]]; then TREE_C=""; tb=stock; else
  [[ $TREE_IN = /* ]] || TREE_IN=$SERV/$TREE_IN
  [[ -d $TREE_IN/python/sglang ]] || { echo "no $TREE_IN/python/sglang"; exit 2; }
  TREE_C=${TREE_IN/#\/home\/ubuntu\/okc-work/\/work}/python; tb=$(basename $TREE_IN)
fi
TAG=${TAG:-ab-$tb}
OUT=$SERV/research/b117/$TAG; mkdir -p $OUT
LOG=$SERV/rig/logs/b117-$TAG-$(date -u +%m%d-%H%M).log
exec >> $LOG 2>&1
echo "=== $(date -u +%FT%TZ) b117 A/B: tree $TREE_IN plan '$PLAN' budget ${BUDGET}s"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if (( used > 2000 )); then echo "GPU not free at slot start (${used} MiB used); abort"; nvidia-smi; exit 1; fi
rc=0
for phase in $PLAN; do
  mode=${phase%%:*}; turns=${phase#*:}
  case $mode in on) lk=1 ;; off) lk=0 ;; *) echo "bad phase $phase"; exit 2 ;; esac
  # skip a phase whose turns are all logged already
  left=0; for t in ${turns//,/ }; do grep -q "\"turn\": \"$t\"" $OUT/$mode.jsonl 2>/dev/null || left=$((left + 1)); done
  (( left == 0 )) && { echo "phase $phase: all turns logged"; continue; }
  if (( $(date +%s) + 240 + ${TURN_EST:-420} > deadline )); then echo "phase $phase: no time left in the slot"; break; fi
  slog=/work/serving/rig/logs/b117-$TAG-server-$mode-$(date -u +%H%M).log
  echo "--- $(date -u +%T) phase $mode ($left turns): server log ${slog/#\/work/\/home\/ubuntu\/okc-work}"
  TREE=$TREE_C LOOKUP=$lk LOG=$slog bash $SERV/research/b117/spec/launch.sh
  sleep 20
  if ! bash $SERV/rig/real/ctl.sh wait 30130 900; then
    echo "server did not come up"; tail -40 ${slog/#\/work/\/home\/ubuntu\/okc-work}; bash $SERV/rig/real/ctl.sh stop; rc=1; break
  fi
  echo "server up at +$(( $(date +%s) - t0 ))s"
  docker exec okc-real python -I /work/serving/research/b117/ab_driver.py --label $mode --turns "$turns" \
    --out /work/serving/research/b117/$TAG --deadline $((deadline - 40)) --turn-est ${TURN_EST:-420} 2>&1 \
    | grep --line-buffered -v "transformers\]"
  drc=${PIPESTATUS[0]}
  echo "driver ($mode) exit $drc at +$(( $(date +%s) - t0 ))s"
  grep -E "Traceback|Error|error:" ${slog/#\/work/\/home\/ubuntu\/okc-work} | grep -v freeze_gc | head -5
  bash $SERV/rig/real/ctl.sh stop
  (( drc == 0 )) || { rc=$drc; break; }
done
python3 $SERV/research/b117/ab_report.py $OUT > $OUT/report.md 2>&1
cat $OUT/report.md
echo "=== $(date -u +%FT%TZ) b117 A/B slot done after $(( $(date +%s) - t0 ))s (rc $rc)"
exit 0
