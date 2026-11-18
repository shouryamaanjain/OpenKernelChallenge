#!/usr/bin/env bash
# Queue 61 (after pl60): the FINAL wt-pl9q9 = snap-PL9q9, patch-PL9q9.diff cc88331d6e82b21b (399,632 B): after the
# audit (research/b90/AUDIT-PL9q9.md) the finalize takes EVEN slices of at most 4,096 rows (a last slice of 8-24
# rows would have left stock's Triton finalize for its torch fallback, e.g. at 12,304 or 8,200 rows).
#   0. bench at the edge sizes: 16,384, 12,304, 10,928, 8,200 rows uniform (GPU alone).
#   1. path forced on -e64b2 (two 8,192-row parts, random BF16 weights, in-server comparison with the fused call).
#   2. the tree's own gating on -e128b2 with the Nov 19 flag set at the rig's scale.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl60 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
T=/work/serving/snap-PL9q9
docker exec okc-serve python3 /work/serving/rig/bench/bf16_loop_bench.py --rows 16384,12304,10928,8200 > logs/bf16-lean4-even.out 2>&1
st "pl61-0 bench of the even-slice finalize: $(grep 'lean4 block 8192 step 0\|Triton .* ms peak' logs/bf16-lean4-even.out | sed 's/ (fp32 reductions)//; s/elements equal to Triton/eq Triton/; s/ | per-expert GEMMs.*//' | cut -c1-190 | tr '\n' ';')"
PLAN="1:58000:3:753:0 4:10000:3:753:0" MODEL=-e64b2 KV=70000 CHUNK=16384 RUNG_S=1200 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_SORT_BF16=1 RIG_BF16_RANDOM=1 RIG_BF16_SORT_CHECK=1" \
  tests/varied_mem.sh $T tq9f --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/varied-tq9f.out 2>&1
S=logs/varied-snap-PL9q9-tq9f/server.log; O=logs/varied-tq9f.out
chk() { grep -h "$1" $S | grep -o "$2 [0-9.e+-]*" | awk '{print $NF}' | sort -g | sed -n "$3"; }
st "pl61-1 snap-PL9q9 (final), path forced, BF16 first + last layers, two 8,192-row parts (no tier, pull): rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); sort checks $(grep -c 'BF16 sort check: rows' $S): equal share $(chk 'sort check: rows' equal 1p)..$(chk 'sort check: rows' equal '$p'), not finite $(grep -h 'BF16 sort check' $S | grep -c 'finite False'); rows of the checked calls: $(grep -h 'BF16 sort check: rows' $S | grep -o 'rows [0-9]*' | sort | uniq -c | awk '{printf "%sx%s ", $1, $3}' | cut -c1-160); on N(0, 1) inputs: $(grep -h 'sort check on N(0, 1) inputs' $S | sed 's/^.*inputs: //' | cut -c1-80 | head -3 | tr '\n' ';')"
TAG=-q9fs1r MODEL=-e128b2 KV=52000 PGM=640 FIRST1=40000 FIRST4=8000 TURNS=6 CHUNK=8196 NO_HICACHE=1 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=2048 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1 RIG_BF16_SORT_CHECK=1" \
  tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 2732 --layernorm-sp-pipeline-pull \
  --layernorm-sp-expert-replicas 2 > logs/shape-q9f-s1r.out 2>&1
S=logs/shape-snap-PL9q9-q9fs1r/server.log; O=logs/shape-q9f-s1r.out
st "pl61-2 snap-PL9q9 (final) under its own gating (model -e128b2), judge shape, three staggered 2,732-row parts + two replica rows + lending + pull, no host tier: $(grep -c 'failed=0' $O) of 2 rungs clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S); $(grep -h 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-100); load line: $(grep -h 'SP pipeline exchange over CUDA IPC' $S | head -1 | sed 's/^.*SP pipeline exchange over CUDA IPC: //' | cut -c1-110); sort checks $(grep -c 'BF16 sort check: rows' $S): equal share $(chk 'sort check: rows' equal 1p)..$(chk 'sort check: rows' equal '$p'), not finite $(grep -h 'BF16 sort check' $S | grep -c 'finite False'); rows of the checked calls: $(grep -h 'BF16 sort check: rows' $S | grep -o 'rows [0-9]*' | sort | uniq -c | awk '{printf "%sx%s ", $1, $3}' | cut -c1-120); $(grep '^rung' $O | cut -c1-110 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
st "queue pl61 done"
