#!/usr/bin/env bash
# Replay all recorded turns under a list of settings against a running replay server (rig-only).
#   run_all.sh RUN [policy/corrupt/rep ...]     (host; runs the driver inside okc-real)
# Default list = validation + policy sweep.
set -euo pipefail
RUN=${1:?run name}; shift
CFGS=("$@")
if [[ ${#CFGS[@]} -eq 0 ]]; then
  CFGS=(model/none/0 model/none/1 model/zero/0 model/shuffle/0 model/window:2100/0 model/shift:1/0 model/shift:-1/0
        lookup:16/none/0 lookup:8/none/0 lookup:5/none/0 streak:8/none/0 oracle/none/0 streakc:8/none/0)
fi
for c in "${CFGS[@]}"; do
  IFS=/ read -r pol cor rep <<< "$c"
  docker exec okc-real python -I /work/serving/rig/replay/driver.py --run "$RUN" --policy "$pol" --corrupt "$cor" --rep "$rep" ${DRIVER_ARGS:-} | tail -1
done
