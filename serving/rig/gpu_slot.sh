#!/usr/bin/env bash
# One GPU job at a time on the H100 (several helpers share it):
#   rig/gpu_slot.sh NAME command [args...]
# Waits for the slot lock, runs the command holding it, and logs start / end in rig/logs/gpu-slot.log. Inside a
# slot the command may stop and start rig servers (./ctl.sh stop, launch.sh, tests/judge_shape_repro.sh, queue
# scripts, benches). OUTSIDE a slot nothing may start, stop or kill a rig server or run a GPU bench: ./ctl.sh stop
# kills every server on the card. Keep a slot under ~60 minutes; split longer work so that others get a turn.
# (Nov 18 11:52 UTC: the lock alone decides. The first version also waited for processes matching
# "tests/chain/queue_pl", which a wrapper running such a script matches itself.)
set -uo pipefail
name=${1:?name}; shift
RIG=/home/ubuntu/okc-work/serving/rig
LOG=$RIG/logs/gpu-slot.log
exec 9> $RIG/logs/gpu-slot.lock
t0=$(date +%s)
flock 9
echo "$(date -u +%FT%TZ) START $name (waited $(( $(date +%s) - t0 ))s): $*" >> $LOG
"$@"; rc=$?
echo "$(date -u +%FT%TZ) END   $name exit $rc after $(( $(date +%s) - t0 ))s" >> $LOG
exit $rc
