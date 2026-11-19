#!/usr/bin/env bash
# guard.sh MINUTES cmd...: run cmd only if it can end by 23:20 UTC (checked when the GPU slot actually starts), and
# kill it at 23:15 UTC at the latest, then stop every rig server (we are inside our own slot), so nothing of ours is on
# the GPU after 23:20.
need=$1; shift
ST=/home/ubuntu/okc-work/serving/research/b127/STATUS.md
now=$(date +%s); hard=$(date -u -d "23:15" +%s)
if (( now + need * 60 > hard + 5 * 60 )); then
  echo "$(date -u +%T) gpu-frontier: skipped (would end after 23:20): $*" >> $ST
  exit 9
fi
timeout --kill-after=30 $(( hard - now )) "$@"; rc=$?
if (( rc == 124 || rc == 137 )); then
  echo "$(date -u +%T) gpu-frontier: hit the 23:15 hard stop: $* (rc $rc); stopping rig servers" >> $ST
  cd /home/ubuntu/okc-work/serving/rig && ./ctl.sh stop > /dev/null 2>&1
fi
exit $rc
