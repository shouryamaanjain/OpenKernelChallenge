#!/usr/bin/env bash
# b117: one recording slot (run it through rig/gpu_slot.sh). Launches the paged real-model server in okc-real with
# recording on, records turns with driver_b117.py until BUDGET seconds after the slot start, stops the server.
# A background watcher verifies every completed turn (verify_record.py) and backs it up (rig/backup.sh).
#   research/b117/slot.sh TRAJ_LIST [TURNS]        env: BUDGET 2100  RUN fresh1
set -uo pipefail
TRAJ=${1:?traj list}; TURNS=${2:-2}
BUDGET=${BUDGET:-2100}; RUN=${RUN:-fresh1}
SERV=/home/ubuntu/okc-work/serving
t0=$(date +%s); deadline=$((t0 + BUDGET))
TAG=$(date -u +%m%d-%H%M)
LOG=$SERV/rig/logs/b117-slot-$TAG.log
exec >> $LOG 2>&1
echo "=== $(date -u +%FT%TZ) b117 slot: traj $TRAJ turns $TURNS budget ${BUDGET}s"
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1)
if (( used > 2000 )); then echo "GPU not free at slot start (${used} MiB used); abort"; nvidia-smi; exit 1; fi
cd $SERV/rig/real
RECORD_DIR=/nvme/records RAM_CACHE_GB=${RAM_CACHE_GB:-100} GPU_CACHE_GB=${GPU_CACHE_GB:-22} MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-60000} \
  LOG=/work/serving/rig/logs/b117-server-$TAG.log ./launch.sh
sleep 20
if ! ./ctl.sh wait 30100 900; then
  echo "server did not come up"; tail -30 $SERV/rig/logs/b117-server-$TAG.log; ./ctl.sh stop; exit 1
fi
echo "server up after $(( $(date +%s) - t0 ))s"

watch_turns() {
  local seen=$SERV/rig/logs/b117-verified.txt
  touch $seen
  while :; do
    for d in $(find /opt/dlami/nvme/okc/records/$RUN -name driver.json -printf '%h\n' 2>/dev/null | sort); do
      [[ -f $d/manifest.json ]] || continue
      grep -qxF "$d" $seen && continue
      echo "$d" >> $seen
      cd_rel=${d#/opt/dlami/nvme/okc}
      docker exec okc-real python -I /work/serving/rig/real/verify_record.py /nvme$cd_rel --model /nvme/muse 2>&1 \
        | grep -v "transformers\]" >> $SERV/rig/logs/b117-verify.log
      bash $SERV/research/b117/backup_fresh1.sh
    done
    sleep 20
  done
}
watch_turns &
WPID=$!

docker exec okc-real python -I /work/serving/research/b117/driver_b117.py --run $RUN --traj "$TRAJ" --turns $TURNS \
  --resume --deadline $((deadline - 45)) --turn-est ${TURN_EST:-450} 2>&1 | grep --line-buffered -v "transformers\]"
rc=${PIPESTATUS[0]}
echo "driver exit $rc at +$(( $(date +%s) - t0 ))s"
./ctl.sh stop
sleep 25   # let the watcher pick up the last turn
kill $WPID 2>/dev/null
wait $WPID 2>/dev/null
bash $SERV/research/b117/backup_fresh1.sh
echo "=== $(date -u +%FT%TZ) b117 slot done after $(( $(date +%s) - t0 ))s (driver rc $rc)"
exit 0
