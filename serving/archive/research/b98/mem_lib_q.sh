# Sourced by research/b98/queue/queue_pl97r.sh (PL9q11 step 5 redone, lead 13:50): allocation recordings at QUARTER the
# judge's sizes on the judge's expert path. Run from rig/ inside a GPU slot.
# record_q TAG TREE BF16_MIN: model -e128h64bl (lead's, 14:05: 128 experts = 32 a rank at TP4: the persistent NVFP4
#   kernel, static expert scratch, as on the judge; 16 + 2 heads a rank as one judge rank; BF16 experts in the LAST layer
#   only, where the judge's pass peaks; -e128b2 fills the card at these passes; QMODEL overrides), lending ON, pull, no tier; 12,288-row passes as three
#   4,096-row parts (judge 49,152 / 16,384); every threshold / 4: last part >= 1,024 rows, SP from 1,024 rows, lending
#   from 1,280 rows, BF16 by expert from BF16_MIN (PL9q9 2,048 = judge 8,192; PL9q11c 1,024 = judge 4,096), 2,048-route
#   blocks; passes of 1,024+ rows recorded. PLAN (first turns / 4): 18,540 (= 74,160: 12,288 + 6,252), 4 x 4,600,
#   9,800 (4,096 x 2 + 1,608), 5,600 (4,096 + 1,504), 1,650 and 1,250 (one-part passes), 2 x 3,000 (4,096 + 1,904):
#   last parts / passes of 1,024-2,047 rows = 4,096-8,191 at the judge's rows. Later turns 190 tokens (753 / 4).
PLAN_Q="1:18540:2:190:0 4:4600:2:190:0 1:9800:2:190:0 1:5600:2:190:0 1:1650:2:190:0 1:1250:2:190:0 2:3000:2:190:0"
record_q() {
  local tag=$1 tree=$2 bmin=$3
  docker exec okc-serve rm -rf /work/serving/rig/alloc/$tag
  PLAN="$PLAN_Q" MODEL=${QMODEL:--e128h64bl} KV=40000 CHUNK=${QCHUNK:-12288} PGM=640 RUNG_S=1200 NO_HICACHE=1 \
    EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_LENDING=1 RIG_MIN_PART_TOKENS=1024 RIG_LEND_MIN_TOKENS=1280 RIG_SORT_BF16_MIN=$bmin RIG_SORT_BF16_BLOCK=2048 RIG_ALLOC_TRACE_ROWS=1024 RIG_ALLOC_TRACE=/work/serving/rig/alloc/$tag RIG_LOG_SORTED=1" \
    tests/varied_mem.sh $tree $tag --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 4096 --layernorm-sp-pipeline-pull --layernorm-sp-min-tokens 1024 > logs/varied-$tag.out 2>&1
  local S=logs/varied-$(basename $tree)-$tag/server.log O=logs/varied-$tag.out
  ./ctl.sh stop > /dev/null 2>&1
  echo "recording $tag ($(basename $tree), ${QMODEL:--e128h64bl}, ${QCHUNK:-12288}-row passes in 4,096-row parts, lending + pull, by expert from $bmin): rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); $(grep 'GPU MiB per rank at ready' $O | cut -c1-90); by-expert calls (rank 0) $(grep -ac 'rig: BF16 by expert' $S); lending $(grep -ah 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-70); passes: $(grep 'prefill batch sizes seen' $O | sed 's/^.*: //' | cut -c1-220)"
}
# replay_q TAG POLICY USERS REPS SEED RANK -> one summary line (judge rows: --scale 4 --pass-rows 49152)
replay_q() {
  local out=logs/replay-$1-$2-u$3-s$5-r$6.out
  timeout 900 docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/$1 --rank $6 --ladder --scale 4 \
    --pass-rows 49152 --policy $2 --users $3 --reps $4 --seed $5 > $out 2>&1
  echo "$1 $2 users $3 x$4 seed $5 rank $6: $(grep -E 'users rep' $out | tail -1 | sed 's/^.*passes; reserved [0-9.]* GiB (//; s/ over the first pass.s start), allocated [0-9.]*,/ at end,/' | cut -c1-90)"
}
analyze_q() {  # TAG RANK
  docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/$1 --analyze --rank $2 \
    > logs/analyze-$1-r$2.out 2>&1
  echo "$1 rank $2 live peak per pass: $(grep 'pass rows' logs/analyze-$1-r$2.out | grep -o 'rows *[0-9]*:.*KB per row)' | sed 's/:.*live at peak/ /' | tr '\n' ';' | cut -c1-1200)"
}
