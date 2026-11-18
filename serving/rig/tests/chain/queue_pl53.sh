#!/usr/bin/env bash
# Queue 53 (after pl44b): wt-pl9q8 = wt-pl9q6 with bounded scratch in the BF16 path: GEMM blocks of 8,192 routes into
# one-size buffers, stock's finalize over 4,096 rows at a time. Why: pl51's replay still read ~2 trims per large pass
# (the 1 GiB dense output and the per-route buffers of a 16,384-row part do not fit what the pass's long-lived blocks
# leave free by the last layer), and the audit's worst case (all routes on one rank) was 392 KiB a row.
#   0. bench (GPU alone): lean3 against lean2 and the fused kernel: uniform routing, then the real model's recorded
#      routing of layers 0 and 61 on the busiest rank.
#   1. model -e64b2 (BF16 first + last layer), TP4, 16,384-row passes as two 8,192-row parts, no tier, pull; path
#      forced (16 experts per rank), N(0, 0.02) BF16 weights, comparison with the fused call on rank 0 (also on
#      N(0, 1) inputs), allocation history recorded.
#   2. replay of the recording (rank 1) at the judge's rows under the tree's bound: fresh 32 users, and the ladder.
#   3. the tree under its own gating: model -e128b2 (32 experts per rank), the Nov 19 flag set at the rig's scale
#      (8,196-row passes as three 2,732-row parts, two replica rows, lending + pull, no tier), thresholds and block
#      scaled to the rig's parts (RIG_SORT_BF16_MIN=2048 RIG_SORT_BF16_BLOCK=2048).
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl44b done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/wt-pl9q8
# (the bench builds the form itself from stock pieces: the image's own sglang)
B="docker exec okc-serve python3 /work/serving/rig/bench/bf16_loop_bench.py"
$B --rows 16384,10928,8192 > logs/bf16-lean3-uniform.out 2>&1
for L in 0 61; do $B --rows 16384,10928 --routes /work/serving/rig/real/analysis/routes_prompt_night1.npy --layer $L --rank -1 > logs/bf16-lean3-L$L.out 2>&1; done
st "pl53-0 bench of the bounded-scratch form (lean3) | uniform: $(grep 'lean3 block 8192' logs/bf16-lean3-uniform.out | sed 's/ (fp32 reductions)//; s/elements equal to Triton/equal to Triton/' | cut -c1-200 | tr '\n' ';') | layer 0 recorded: $(grep 'lean3 block 8192\|Triton .* ms peak' logs/bf16-lean3-L0.out | sed 's/ (fp32 reductions)//' | cut -c1-200 | tr '\n' ';') | layer 61 recorded: $(grep 'lean3 block 8192\|Triton .* ms peak' logs/bf16-lean3-L61.out | sed 's/ (fp32 reductions)//' | cut -c1-200 | tr '\n' ';')"
docker exec okc-serve rm -rf /work/serving/rig/alloc/tq8
PLAN="1:58000:3:753:0 4:10000:3:753:0" MODEL=-e64b2 KV=70000 CHUNK=16384 RUNG_S=1200 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_SORT_BF16=1 RIG_BF16_RANDOM=1 RIG_BF16_SORT_CHECK=1 RIG_ALLOC_TRACE=/work/serving/rig/alloc/tq8" \
  tests/varied_mem.sh $T tq8 --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/varied-tq8.out 2>&1
S=logs/varied-wt-pl9q8-tq8/server.log; O=logs/varied-tq8.out
chk() { grep -h "$1" $S | grep -o "$2 [0-9.e+-]*" | awk '{print $NF}' | sort -g | sed -n "$3"; }
st "pl53-1 wt-pl9q8 (BF16 experts by expert, bounded scratch), BF16 first + last layers, two 8,192-row parts (no tier, pull): rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S) on 4 ranks over $(grep -h 'seg map' $S | grep -o 'seg map [0-9]*' | awk '{print $3}' | sort -n | tail -1) passes; peak reserved $(grep -o 'peak [0-9.]*' $S | awk '{print $2}' | sort -n | tail -1) GiB; sort checks $(grep -c 'BF16 sort check: rows' $S): equal share $(chk 'sort check: rows' equal 1p)..$(chk 'sort check: rows' equal '$p'), largest ulp $(chk 'sort check: rows' 'max ulp' '$p'), not finite $(grep -h 'BF16 sort check' $S | grep -c 'finite False'); on N(0, 1) inputs: $(grep -h 'sort check on N(0, 1) inputs' $S | sed 's/^.*inputs: //' | cut -c1-110 | head -3 | tr '\n' ';'); inputs: $(grep -h 'sort check input' $S | head -2 | sed 's/^.*check input: //' | cut -c1-140 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
one() {  # policy users reps
  timeout 600 docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/tq8 --rank 1 --ladder --scale 2 --policy $1 --users $2 --reps $3 > logs/replay-tq8-$1-u$2.out 2>&1
  echo "$1 $2 users x$3: $(grep -E 'users rep' logs/replay-tq8-$1-u$2.out | tail -1 | sed 's/^.*passes; reserved [0-9.]* GiB (//; s/ over the first pass.s start), allocated [0-9.]*,/ at end,/' | cut -c1-90)"
}
st "pl53-2 replay of wt-pl9q8's history (rank 1) at the judge's rows | $(one soft:7.0 32 1) | $(one soft:7.0 1,4,16,32 3) | $(one none 32 1) | live peak per pass: $(docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/tq8 --analyze --rank 1 2>&1 | grep 'pass rows' | grep -o 'rows *[0-9]*:.*KB per row)' | sed 's/:.*live at peak/ /' | head -5 | tr '\n' ';' | cut -c1-260)"
TAG=-q8s1r MODEL=-e128b2 KV=52000 PGM=640 FIRST1=40000 FIRST4=8000 TURNS=6 CHUNK=8196 NO_HICACHE=1 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=2048 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1 RIG_BF16_SORT_CHECK=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 2732 --layernorm-sp-pipeline-pull \
  --layernorm-sp-expert-replicas 2 > logs/shape-q8-s1r.out 2>&1
S=logs/shape-wt-pl9q8-q8s1r/server.log; O=logs/shape-q8-s1r.out
st "pl53-3 wt-pl9q8 under its own gating (model -e128b2, 32 experts per rank), judge shape, three staggered 2,732-row parts + two replica rows + lending + pull, no host tier: $(grep -c 'failed=0' $O) of 2 rungs clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); tracebacks $(grep -c Traceback $S); trims $(grep -c 'rig: cache trim' $S); $(grep 'GPU MiB per rank at' $O | cut -c1-110); $(grep -h 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-100); sort checks $(grep -c 'BF16 sort check: rows' $S): equal share $(chk 'sort check: rows' equal 1p)..$(chk 'sort check: rows' equal '$p'), largest ulp $(chk 'sort check: rows' 'max ulp' '$p'), not finite $(grep -h 'BF16 sort check' $S | grep -c 'finite False'); on N(0, 1) inputs: $(grep -h 'sort check on N(0, 1) inputs' $S | sed 's/^.*inputs: //' | cut -c1-110 | head -3 | tr '\n' ';'); rows of the checked calls: $(grep -h 'BF16 sort check: rows' $S | grep -o 'rows [0-9]*' | sort | uniq -c | awk '{printf "%sx%s ", $1, $3}' | cut -c1-120); $(grep '^rung' $O | cut -c1-110 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl53 done"
