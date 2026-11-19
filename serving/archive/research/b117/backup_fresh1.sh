#!/usr/bin/env bash
# b117: back up ONLY the fresh recordings (rig/backup.sh copies every record set, incl. place1 at 4 GB per turn,
# which filled the root volume on Nov 19 08:54). Makes new records world-readable first (record.safetensors is
# written 0600 by root inside okc-real), then copies complete turns (manifest.json + driver.json present).
#   research/b117/backup_fresh1.sh            one pass
#   research/b117/backup_fresh1.sh --watch    every 15 s until UNTIL (unix seconds, default +4 h)
set -uo pipefail
RUN=${RUN:-fresh1}
SRC=/opt/dlami/nvme/okc/records/$RUN
DST=/home/ubuntu/okc-work/serving/backup/records/$RUN
LOG=/home/ubuntu/okc-work/serving/rig/logs/b117-backup.log
once() {
  [[ -d $SRC ]] || return 0
  if [[ -n $(find $SRC -name record.safetensors ! -perm -o=r 2>/dev/null | head -1) ]]; then
    docker exec okc-real chmod -R a+rX /nvme/records/$RUN
  fi
  local free_gb
  free_gb=$(df -BG --output=avail / | tail -1 | tr -dc 0-9)
  if (( free_gb < 20 )); then echo "$(date -u +%T) root volume has only ${free_gb} GB free: backup skipped" >> $LOG; return 0; fi
  mkdir -p $DST
  (cd $SRC && find . -name driver.json -printf '%h\n' | while read -r d; do [[ -f $d/manifest.json ]] && echo "$d"; done | sort) > /tmp/b117-backup-turns.txt
  rsync -a --files-from=/tmp/b117-backup-turns.txt -r $SRC/ $DST/
  [[ -f $SRC/driver_summary.jsonl ]] && cp $SRC/driver_summary.jsonl $DST/
  echo "$(date -u +%T) backed up $(find $DST -name manifest.json | wc -l) $RUN turns ($(du -sh $DST | cut -f1))" >> $LOG
}
if [[ ${1:-} == --watch ]]; then
  UNTIL=${UNTIL:-$(( $(date +%s) + 14400 ))}
  while (( $(date +%s) < UNTIL )); do
    n_src=$(find $SRC -name manifest.json 2>/dev/null | wc -l); n_dst=$(find $DST -name manifest.json 2>/dev/null | wc -l)
    (( n_src != n_dst )) || [[ -n $(find $SRC -name record.safetensors ! -perm -o=r 2>/dev/null | head -1) ]] && once
    sleep 15
  done
else
  once
fi
