#!/usr/bin/env bash
# b117 urgent slot (main thread 12:17): verification check of the lookup candidate on the paged real target.
#   1. lookup OFF, logprobs (top-3): t00209/012, t00204/004
#   2. same OFF server: teacher-forced prefill probes at the ON run's divergence points (t00209/012@53, t00204/004@167):
#      prompt + ON reply prefix, input top-3 logprobs = the target's non-speculative distribution there
#   3. lookup ON, logprobs: t00209/012
#   4. lookup OFF, logprobs: t00222/009 if the budget allows
# Run through rig/gpu_slot.sh. Results: research/b117/ab-cand/{offlp,probe,onlp}.jsonl
set -uo pipefail
SERV=/home/ubuntu/okc-work/serving
TREE_C=/work/serving/research/b119/tree-cand/python
OUTC=/work/serving/research/b117/ab-cand
BUDGET=${BUDGET:-2100}
t0=$(date +%s); deadline=$((t0 + BUDGET))
LOG=$SERV/rig/logs/b117-urgent-$(date -u +%m%d-%H%M).log
exec >> $LOG 2>&1
echo "=== $(date -u +%FT%TZ) b117 urgent slot"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if (( used > 2000 )); then echo "GPU not free (${used} MiB)"; exit 1; fi
start() {  # $1 = lookup 1|0, $2 = tag
  local slog=/work/serving/rig/logs/b117-urgent-server-$2-$(date -u +%H%M).log
  echo "--- $(date -u +%T) server lookup=$1: ${slog/#\/work/\/home\/ubuntu\/okc-work}"
  TREE=$TREE_C LOOKUP=$1 LOG=$slog bash $SERV/research/b117/spec/launch.sh
  sleep 20
  bash $SERV/rig/real/ctl.sh wait 30130 900 || { echo "server did not come up"; tail -30 ${slog/#\/work/\/home\/ubuntu\/okc-work}; bash $SERV/rig/real/ctl.sh stop; exit 1; }
  echo "server up at +$(( $(date +%s) - t0 ))s"
}
drv() { docker exec okc-real python -I /work/serving/research/b117/ab_driver.py --out $OUTC --deadline $((deadline - 40)) "$@" 2>&1 | grep --line-buffered -v "transformers\]"; }
start 0 off
drv --label offlp --logprobs --turn-est 450 --turns t00209/012,t00204/004
drv --label probe --probe t00209/012@53@on,t00204/004@167@on
bash $SERV/rig/real/ctl.sh stop
if (( $(date +%s) + 200 + 520 < deadline )); then
  start 1 on
  drv --label onlp --logprobs --turn-est 520 --turns t00209/012
  bash $SERV/rig/real/ctl.sh stop
else
  echo "no time for the ON rerun"
fi
if (( $(date +%s) + 200 + 420 < deadline )); then
  start 0 off2
  drv --label offlp --logprobs --turn-est 420 --turns t00222/009
  bash $SERV/rig/real/ctl.sh stop
fi
echo "=== $(date -u +%FT%TZ) b117 urgent slot done after $(( $(date +%s) - t0 ))s"
exit 0
