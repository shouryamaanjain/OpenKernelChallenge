#!/usr/bin/env bash
# b105: does a size-class allocator setting (applied AFTER the load, as a runtime toggle) cut the pass peak of the
# caching allocator? Replays of builder 1's recordings (rig/alloc/mq9D = snap-PL9q9, mq11D = snap-PL9q11a, layout D at
# half scale) at the judge's rows. Run inside rig/gpu_slot.sh. One line per replay in research/b105/sweep.txt.
cd /home/ubuntu/okc-work/serving/rig
OUT=/home/ubuntu/okc-work/serving/research/b105/sweep.txt
one() {  # TAG SOFT USERS REPS CONF
  local tag=$1 soft=$2 users=$3 reps=$4 conf=$5 log=/home/ubuntu/okc-work/serving/research/b105/logs/$1-s$2-u$3-${5//[:,]/_}.out
  timeout 900 docker exec okc-serve python3 /work/serving/research/b105/alloc_replay_ac.py /work/serving/rig/alloc/$tag --rank 1 --ladder --scale 2 \
    --pass-rows 49152 --policy soft:$soft --users $users --reps $reps --seed 1 ${conf:+--after-load-conf $conf} > $log 2>&1
  echo "$tag soft:$soft users $users x$reps conf ${conf:-default}: $(grep -E 'users rep' $log | tail -1 | sed 's/^.*passes; reserved [0-9.]* GiB (//; s/ over the first pass.s start), allocated [0-9.]*,/ at end,/' | cut -c1-90) $(grep -c -i 'error\|Traceback' $log | sed 's/^0$//; s/^[1-9].*/ERRORS/')" >> $OUT
}
mkdir -p /home/ubuntu/okc-work/serving/research/b105/logs
for tag in mq11D mq9D; do
  for conf in "" roundup_power2_divisions:8 roundup_power2_divisions:4 roundup_power2_divisions:16 max_split_size_mb:256 max_split_size_mb:1024 expandable_segments:True; do
    for soft in 10.5 9.0 8.25 7.5; do
      one $tag $soft 32 1 "$conf"
      one $tag $soft 1,4,16,32 3 "$conf"
    done
  done
done
echo "sweep done $(date -u +%T)" >> $OUT
