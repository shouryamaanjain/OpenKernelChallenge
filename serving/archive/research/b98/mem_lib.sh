# Sourced by rig/tests/chain/queue_pl97.sh / queue_pl98.sh (PL9q11 step 5): allocation recordings at HALF the judge's
# sizes and their replays at the judge's rows. Run from rig/ inside a GPU slot.
# record TAG TREE CHUNK BF16_MIN: model -e64b2 (BF16 experts in layers 0 and 4; 16 experts a rank, so the by-expert path
#   is forced without lending: RIG_SORT_BF16=1), 8,192-row parts (judge 16,384), no tier, pull; every judge threshold
#   halved: last part >= 2,048 rows (RIG_MIN_PART_TOKENS), SP from 2,048 rows, BF16 by expert from BF16_MIN (PL9q9
#   4,096 = judge 8,192; PL9q11 2,048 = judge 4,096), 4,096-route blocks (judge 8,192); passes of 2,048+ rows recorded.
#   PLAN: the pl62 rungs (58,000-token lone prompt; 4 x 14,000) plus prompts whose passes end in a part (or are a pass)
#   of 2,048-4,095 rows = 4,096-8,191 at the judge's rows: 19,500 (8,192 x 2 + 3,116 in layout D), 11,000, 3,300,
#   2,500, 2 x 6,000.
PLAN_Q11="1:58000:2:753:0 4:14000:2:753:0 1:19500:2:753:0 1:11000:2:753:0 1:3300:2:753:0 1:2500:2:753:0 2:6000:2:753:0"
record() {
  local tag=$1 tree=$2 chunk=$3 bmin=$4
  docker exec okc-serve rm -rf /work/serving/rig/alloc/$tag
  PLAN="$PLAN_Q11" MODEL=-e64b2 KV=80000 CHUNK=$chunk RUNG_S=1200 NO_HICACHE=1 \
    EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_SORT_BF16=1 RIG_SORT_BF16_MIN=$bmin RIG_SORT_BF16_BLOCK=4096 RIG_MIN_PART_TOKENS=2048 RIG_ALLOC_TRACE_ROWS=2048 RIG_ALLOC_TRACE=/work/serving/rig/alloc/$tag RIG_LOG_SORTED=1" \
    tests/varied_mem.sh $tree $tag --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull --layernorm-sp-min-tokens 2048 > logs/varied-$tag.out 2>&1
  local S=logs/varied-$(basename $tree)-$tag/server.log O=logs/varied-$tag.out
  ./ctl.sh stop > /dev/null 2>&1
  echo "recording $tag ($(basename $tree), chunk $chunk, by expert from $bmin): rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); $(grep 'GPU MiB per rank at ready' $O | cut -c1-90); by-expert calls (rank 0) $(grep -ac 'rig: BF16 by expert' $S); passes: $(grep 'prefill batch sizes seen' $O | sed 's/^.*: //' | cut -c1-200)"
}
# replay TAG PASS_ROWS POLICY USERS REPS SEED RANK -> one summary line
replay() {
  local out=logs/replay-$1-$3-u$4-s$6-r$7.out
  timeout 900 docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/$1 --rank $7 --ladder --scale 2 \
    --pass-rows $2 --policy $3 --users $4 --reps $5 --seed $6 > $out 2>&1
  echo "$1 $3 users $4 x$5 seed $6 rank $7: $(grep -E 'users rep' $out | tail -1 | sed 's/^.*passes; reserved [0-9.]* GiB (//; s/ over the first pass.s start), allocated [0-9.]*,/ at end,/' | cut -c1-90)"
}
analyze() {  # TAG RANK
  docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/$1 --analyze --rank $2 \
    > logs/analyze-$1-r$2.out 2>&1
  echo "$1 rank $2 live peak per pass: $(grep 'pass rows' logs/analyze-$1-r$2.out | grep -o 'rows *[0-9]*:.*KB per row)' | sed 's/:.*live at peak/ /' | tr '\n' ';' | cut -c1-900)"
}
