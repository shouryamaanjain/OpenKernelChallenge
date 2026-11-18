#!/usr/bin/env bash
# b105 part 2: bound of a single allocation pool (every block from the default stream's pool) on the same replays.
cd /home/ubuntu/okc-work/serving/rig
OUT=/home/ubuntu/okc-work/serving/research/b105/streams.txt
one() {  # TAG SOFT USERS REPS EXTRA...
  local tag=$1 soft=$2 users=$3 reps=$4; shift 4
  local log=/home/ubuntu/okc-work/serving/research/b105/logs/one-$tag-s$soft-u$users-$(echo "$*" | tr -c 'a-zA-Z0-9\n' '_').out
  timeout 900 docker exec okc-serve python3 /work/serving/research/b105/alloc_replay_ac.py /work/serving/rig/alloc/$tag --rank 1 --ladder --scale 2 \
    --pass-rows 49152 --policy soft:$soft --users $users --reps $reps --seed 1 "$@" > $log 2>&1
  echo "$tag soft:$soft users $users x$reps $*: $(grep -E 'users rep' $log | tail -1 | sed 's/^.*passes; reserved [0-9.]* GiB (//; s/ over the first pass.s start), allocated [0-9.]*,/ at end,/' | cut -c1-90) $(grep -c -i 'error\|Traceback' $log | sed 's/^0$//; s/^[1-9].*/ERRORS/')" >> $OUT
}
for tag in mq11D mq9D; do
  for soft in 10.5 9.0 8.25 7.5 6.75 6.0; do
    one $tag $soft 32 1 --one-stream
    one $tag $soft 1,4,16,32 3 --one-stream
    one $tag $soft 1,4,16,32 3 --one-stream --after-load-conf roundup_power2_divisions:8
  done
done
echo "streams done $(date -u +%T)" >> $OUT
