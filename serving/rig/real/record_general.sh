#!/usr/bin/env bash
# Record whole-prompt expert routing of NON-coding prompts on the real model (rig-only, host).
#   record_general.sh RUN [TOKENS]      e.g. record_general.sh gen1 32000
# Same server setup as record_place.sh; prompts from routes_general.py (public general-text datasets).
# Exports rig/real/analysis/routes_long_<RUN>.npy (+ .bounds.npy). Log in logs/place-<RUN>.log.
set -uo pipefail
RUN=$1; TOKENS=${2:-32000}
RIG=/home/ubuntu/okc-work/serving/rig/real
cd $RIG
exec >> logs/place-$RUN.log 2>&1
echo "=== $(date -u +%FT%TZ) record_general $RUN tokens $TOKENS"
./ctl.sh stop || true
RECORD_DIR=/nvme/records EXTRA_ENV="RIG_RECORD_TAIL=200000" RAM_CACHE_GB=0 LOG=/work/serving/rig/real/logs/server-place-$RUN.log ./launch.sh
sleep 20
./ctl.sh wait 30100 3600 || { echo "server did not come up"; tail -5 logs/server-place-$RUN.log; exit 1; }
docker exec okc-real python -I /work/serving/rig/real/routes_general.py --run $RUN --tokens $TOKENS 2>&1 | grep -v "transformers\]\|Warning"
docker exec okc-real python -I /work/serving/rig/real/analysis/export_long_routes.py /nvme/records/$RUN /work/serving/rig/real/analysis/routes_long_$RUN.npy 2>&1 | tail -3
./ctl.sh stop
echo "=== $(date -u +%FT%TZ) record_general $RUN done"
