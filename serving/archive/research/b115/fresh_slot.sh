#!/usr/bin/env bash
# b115 job F slot: dense lattice dump + live model-walk replay on every fresh1 turn present now.
#   rig/gpu_slot.sh b115-F bash research/b115/fresh_slot.sh RUN
set -uo pipefail
RUN=${1:?run}
S=/home/ubuntu/okc-work/serving
echo "b115-F slot $RUN start: $(find /opt/dlami/nvme/okc/records/fresh1 -name manifest.json | wc -l) fresh1 turns $(date -u +%T)" >> $S/rig/logs/chain-pl.status
DRIVER=fresh_driver.py KEEP_GOING=1 DRIVER_TIMEOUT=900 bash $S/research/b115/run_slot.sh F-$RUN \
  "--run $RUN --policy dense --conc 4" "--run $RUN --policy model --conc 4"
rc=$?
echo "b115-F slot $RUN done rc=$rc $(date -u +%T)" >> $S/rig/logs/chain-pl.status
exit $rc
