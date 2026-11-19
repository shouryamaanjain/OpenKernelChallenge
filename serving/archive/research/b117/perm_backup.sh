#!/usr/bin/env bash
# b117: record.safetensors is written by root in okc-real with mode 0600 (safetensors save_file), so the host's
# rig/backup.sh cannot read it. Every 15 s: make new fresh1 files world-readable (docker exec chmod) and, when
# something changed, run one backup pass. Runs until killed or until UNTIL (unix seconds).
set -uo pipefail
RUN=${RUN:-fresh1}; UNTIL=${UNTIL:-0}
SERV=/home/ubuntu/okc-work/serving
while :; do
  n=$(find /opt/dlami/nvme/okc/records/$RUN -name record.safetensors ! -perm -o=r 2>/dev/null | wc -l)
  if (( n > 0 )); then
    docker exec okc-real chmod -R a+rX /nvme/records/$RUN
    echo "$(date -u +%T) chmod $n record(s)" >> $SERV/rig/logs/b117-backup.log
    bash $SERV/rig/backup.sh >> $SERV/rig/logs/b117-backup.log 2>&1
  fi
  (( UNTIL > 0 && $(date +%s) > UNTIL )) && exit 0
  sleep 15
done
