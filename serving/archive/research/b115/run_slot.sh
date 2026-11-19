#!/usr/bin/env bash
# b115: one GPU slot = start the b115 replay server, run driver invocations, stop the server.
#   rig/gpu_slot.sh b115-NAME bash research/b115/run_slot.sh NAME "driver args" ["driver args" ...]
# Env passed to launch.sh (MAX_TOTAL_TOKENS, B115_CTX_KEEP, DRAFT_GRAPH, ...). Logs: rig/logs/b115-*.log
set -uo pipefail
NAME=${1:?name}; shift
B=/home/ubuntu/okc-work/serving/research/b115
CTL=/home/ubuntu/okc-work/serving/rig/replay/ctl.sh
PORT=${PORT:-30215}
export PORT LOG=/work/serving/rig/logs/b115-server-$NAME.log
DLOG=/home/ubuntu/okc-work/serving/rig/logs/b115-driver-$NAME.log
echo "# $(date -u +%FT%TZ) slot $NAME" >> $DLOG
bash $B/launch.sh
if ! bash $CTL wait $PORT 900 >> $DLOG 2>&1; then
  echo "server did not come up" >> $DLOG
  tail -40 /home/ubuntu/okc-work/serving/rig/logs/b115-server-$NAME.log >> $DLOG
  bash $CTL stop $PORT >> $DLOG 2>&1
  exit 1
fi
rc=0
for a in "$@"; do
  echo "# $(date -u +%FT%TZ) driver $a" >> $DLOG
  timeout ${DRIVER_TIMEOUT:-1500} docker exec okc-real python -I /work/serving/research/b115/${DRIVER:-driver.py} --port $PORT $a >> $DLOG 2>&1 || { rc=1; [[ ${KEEP_GOING:-0} == 1 ]] || break; }
done
bash $CTL stop $PORT >> $DLOG 2>&1
echo "# $(date -u +%FT%TZ) slot $NAME done rc=$rc" >> $DLOG
exit $rc
