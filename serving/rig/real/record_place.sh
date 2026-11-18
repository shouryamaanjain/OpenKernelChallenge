#!/usr/bin/env bash
# Record whole-prompt expert routing on the real model for the static-placement fit (rig-only, host).
#   record_place.sh RUN ROWS [TOKENS]      e.g. record_place.sh place1 10-45 74000
# Starts the paged real-model server (prefill only matters, so no pinned RAM cache), sends one long prompt
# per public OpenHands trajectory (routes_long.py), exports rig/real/analysis/routes_long_<RUN>.npy
# (+ .bounds.npy) and stops the server. Takes the GPU for 3-4 minutes per prompt; log in logs/place-<RUN>.log.
set -uo pipefail
RUN=$1; ROWS=$2; TOKENS=${3:-74000}
RIG=/home/ubuntu/okc-work/serving/rig/real
cd $RIG
exec >> logs/place-$RUN.log 2>&1
echo "=== $(date -u +%FT%TZ) record_place $RUN rows $ROWS tokens $TOKENS"
./ctl.sh stop || true
RECORD_DIR=/nvme/records EXTRA_ENV="RIG_RECORD_TAIL=200000" RAM_CACHE_GB=0 LOG=/work/serving/rig/real/logs/server-place-$RUN.log ./launch.sh
sleep 20
./ctl.sh wait 30100 3600 || { echo "server did not come up"; tail -5 logs/server-place-$RUN.log; exit 1; }
docker exec okc-real python -I /work/serving/rig/real/routes_long.py --run $RUN --traj $ROWS --tokens $TOKENS 2>&1 | grep -v "transformers\]\|Warning"
docker exec okc-real python -I /work/serving/rig/real/analysis/export_long_routes.py /nvme/records/$RUN /work/serving/rig/real/analysis/routes_long_$RUN.npy 2>&1 | tail -3
./ctl.sh stop
echo "=== $(date -u +%FT%TZ) record_place $RUN done"
