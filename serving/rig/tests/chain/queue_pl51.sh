#!/usr/bin/env bash
# Queue 51 (after pl44, before pl46): pl50 again on the final wt-pl9q6 (fixed-size buffers, fp32 GEMM reductions,
# 399,869 B) with NON-TRIVIAL BF16 weights for the comparison (RIG_BF16_RANDOM=1: pl50 compared equal 1.0000
# everywhere, i.e. the dummy BF16 weights give outputs the check cannot tell apart). wt-pl9q6 = PL9q1 + the BF16 experts of an eager SP pass of 8,192+ rows as one
# cuBLAS GEMM pair per expert on the rows routed to it (stock's activation and finalize around them; bench
# bf16_loop_bench.py "lean2": x0.63 of the fused kernel's time at 16,384 rows, a third of its scratch).
#   1. model -e64b2 (BF16 first + last layer), TP4, 16,384-row passes as two 8,192-row parts, no tier, pull; the
#      path forced without the lending flag (RIG_SORT_BF16=1: 16 experts per rank), in-server comparison with the
#      fused call on rank 0 (RIG_BF16_SORT_CHECK=1), allocation history recorded.
#   2. replay of the recording (rank 1) at the judge's rows under the tree's bound: fresh 32 users, and the ladder.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl44 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
docker exec okc-serve rm -rf /work/serving/rig/alloc/tq6b
PLAN="1:58000:3:753:0 4:10000:3:753:0" MODEL=-e64b2 KV=70000 CHUNK=16384 RUNG_S=1200 NO_HICACHE=1 EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_SORT_BF16=1 RIG_BF16_RANDOM=1 RIG_BF16_SORT_CHECK=1 RIG_ALLOC_TRACE=/work/serving/rig/alloc/tq6b" \
  tests/varied_mem.sh /work/serving/wt-pl9q6 tq6b --layernorm-sp-pipeline-part-tokens 8192 --layernorm-sp-pipeline-pull > logs/varied-tq6b.out 2>&1
S=logs/varied-wt-pl9q6-tq6b/server.log; O=logs/varied-tq6b.out
st "pl51-1 wt-pl9q6 (BF16 experts as per-expert GEMMs), BF16 first + last layers, two 8,192-row parts (no tier, pull): rungs clean $(grep -c 'failed=0' $O) of $(grep -c '^rung' $O); exceptions $(grep -c 'Scheduler hit an exception' $S); OOM $(grep -c OutOfMemory $S); trims $(grep -c 'rig: cache trim' $S) on 4 ranks over $(grep -h 'seg map' $S | grep -o 'seg map [0-9]*' | awk '{print $3}' | sort -n | tail -1) passes; peak reserved $(grep -o 'peak [0-9.]*' $S | awk '{print $2}' | sort -n | tail -1) GiB; sort checks $(grep -c 'BF16 sort check' $S): equal share $(grep -h 'BF16 sort check' $S | grep -o 'equal [0-9.]*' | awk '{print $2}' | sort -n | head -1)..$(grep -h 'BF16 sort check' $S | grep -o 'equal [0-9.]*' | awk '{print $2}' | sort -n | tail -1), mean |value| $(grep -h 'BF16 sort check' $S | grep -o 'value| [0-9.e+-]*' | awk '{print $2}' | sort -g | head -1)..$(grep -h 'BF16 sort check' $S | grep -o 'value| [0-9.e+-]*' | awk '{print $2}' | sort -g | tail -1), largest ulp $(grep -h 'BF16 sort check' $S | grep -o 'max ulp [0-9.]*' | awk '{print $3}' | sort -n | tail -1), not finite $(grep -c 'BF16 sort check.*finite False' $S); $(grep -h 'BF16 sort check' $S | sed 's/^.*rows/rows/' | head -2 | cut -c1-90 | tr '\n' ';')"
./ctl.sh stop > /dev/null 2>&1
one() {  # policy users reps
  timeout 600 docker exec okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/tq6b --rank 1 --ladder --scale 2 --policy $1 --users $2 --reps $3 > logs/replay-tq6b-$1-u$2.out 2>&1
  echo "$1 $2 users x$3: $(grep -E 'users rep' logs/replay-tq6b-$1-u$2.out | tail -1 | sed 's/^.*passes; reserved [0-9.]* GiB (//; s/ over the first pass.s start), allocated [0-9.]*,/ at end,/' | cut -c1-90)"
}
st "pl51-2 replay of wt-pl9q6's history (rank 1) at the judge's rows | $(one soft:7.0 32 1) | $(one soft:7.0 1,4,16,32 3) | $(one none 32 1) | live peak per pass: $(docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 /work/serving/rig/analysis/alloc_replay.py /work/serving/rig/alloc/tq6b --analyze --rank 1 2>&1 | grep 'pass rows' | grep -o 'rows *[0-9]*:.*KB per row)' | sed 's/:.*live at peak/ /' | head -5 | tr '\n' ';' | cut -c1-260)"
st "queue pl51 done"
