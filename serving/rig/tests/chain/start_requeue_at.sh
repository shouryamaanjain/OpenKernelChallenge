#!/usr/bin/env bash
# start_requeue_at.sh HHMM: wait until HHMM UTC, then run queues pl33-pl35 (detached from the caller).
cd /home/ubuntu/okc-work/serving/rig
until [[ $(date -u +%H%M) > $1 || $(date -u +%H%M) == $1 ]]; do sleep 20; done
exec tests/chain/requeue_pl33_35.sh
