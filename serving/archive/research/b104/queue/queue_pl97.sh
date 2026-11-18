#!/usr/bin/env bash
# Queue 97 (Nov 18, builder b104; run inside rig/gpu_slot.sh), three modes on a PL9q12 tree:
#   queue_pl97.sh ready TREE   cold start (COLD=1: empty cache home) with the judge's prefill graph cap (PGM=2048) up to
#                              ready only, no rungs (at PGM=2048 a TP4 rig is full at the first SP pass, lead's cold9 /
#                              cold9b): the JIT modules and our Triton variants at ready (F1's every width x weight,
#                              route_rows, expert_lending, verify_attention). -e128h64bl, the layout of the lead's cold9b
#                              (no replica rows: with 2 the rig misses KV room at 0.85 and OOMs in graph capture at 0.87).
#   queue_pl97.sh func TREE    cold start at PGM=640 with the pl80 layout (-e128b2, 9,216-row passes as three 3,072-row
#                              parts, lending + pull, 2 replica rows), rungs of 1 and 4 conversations x 13 turns: no hang,
#                              no traceback, and no F1 module new after ready.
#   queue_pl97.sh rep R TREE   R replica rows, warm cache: -e128-real, 9,216-row passes as three 3,072-row parts, lending
#                              + pull, decode-heavy rungs of 1 / 4 / 16 conversations x 4 turns x 220 tokens.
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
./ctl.sh stop > /dev/null 2>&1 || true
export RIG_LAZY=1
MODE=${1:?ready, func or rep}
rungs() { grep '^rung' $1 | sed 's/ (first turn [0-9]*)//' | cut -c1-90 | tr '\n' ';'; }
health() { echo "hung $(grep -c 'HUNG' $1); exceptions $(grep -ac 'Scheduler hit an exception' $2); OOM $(grep -ac OutOfMemory $2); tracebacks $(grep -ac Traceback $2) (shutdown CancelledError $(grep -a -A14 Traceback $2 | grep -ac CancelledError))"; }
if [[ $MODE == ready ]]; then
  T=${2:?tree}; N=shape-$(basename $T)-ready2048; O=logs/$N.out; S=logs/$N/server.log
  COLD=1 TAG=-ready2048 MODEL=-e128h64bl KV=52000 PGM=2048 RUNGS=" " CHUNK=12288 NO_HICACHE=1 READY_S=2400 \
    EXTRA_ENV="RIG_SORT_BF16_MIN=4096 RIG_SORT_BF16_BLOCK=4096 RIG_BF16_RANDOM=1" \
    tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 12288 --layernorm-sp-pipeline-part-tokens 4096 \
    --layernorm-sp-pipeline-pull > $O 2>&1
  python3 /home/ubuntu/okc-work/serving/research/b104/cold_report.py logs/$N > logs/$N/cold-report.txt 2>&1
  st "pl97 [b104 ready, PGM=2048] $T cold start to ready (-e128h64bl, 12,288-row passes as 3 x 4,096, lending + pull, no replica rows): $(grep -a 'GPU MiB per rank at ready' $O | cut -c1-90); $(grep -a 'launch failed' $O) $(head -2 logs/$N/cold-report.txt | tr '\n' ';' | cut -c1-1500); $(health $O $S)"
elif [[ $MODE == func ]]; then
  T=${2:?tree}; N=shape-$(basename $T)-func640; O=logs/$N.out; S=logs/$N/server.log
  COLD=1 TAG=-func640 MODEL=-e128b2 KV=52000 PGM=640 FIRST1=40000 FIRST4=9000 TURNS=13 RUNGS="1 4" CHUNK=9216 NO_HICACHE=1 RUNG_S=2400 \
    EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=1024 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1" \
    tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 \
    --layernorm-sp-pipeline-pull --layernorm-sp-expert-replicas 2 > $O 2>&1
  python3 /home/ubuntu/okc-work/serving/research/b104/cold_report.py logs/$N > logs/$N/cold-report.txt 2>&1
  F1NEW=$(comm -13 <(sort logs/$N/cache-ready.txt) <(sort logs/$N/cache-c4.txt 2>/dev/null || sort logs/$N/cache-c1.txt) | grep -c rms_norm_torch_order)
  st "pl97 [b104 func, PGM=640] $T (pl80 layout, 2 replica rows): $(grep -c 'failed=0' $O) of 2 rungs clean; $(rungs $O) $(health $O $S); F1 files new after ready: $F1NEW | $(tr '\n' ';' < logs/$N/cold-report.txt | cut -c1-1200)"
elif [[ $MODE == rep ]]; then
  R=${2:?replica rows}; T=${3:?tree}; N=shape-$(basename $T)-rep$R; O=logs/$N.out; S=logs/$N/server.log
  LOAD_FORMAT=auto TAG=-rep$R MODEL=-e128-real KV=60000 PGM=640 FIRST1=12000 FIRST4=2500 TURNS=4 RUNGS="1 4 16" CHUNK=9216 NO_HICACHE=1 RUNG_S=2400 \
    EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024" \
    tests/judge_shape_repro.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 \
    --layernorm-sp-pipeline-pull --layernorm-sp-expert-replicas $R > $O 2>&1
  st "pl97 [b104 rep $R] $T --layernorm-sp-expert-replicas $R (-e128-real, 3 x 3,072-row parts, lending + pull, rungs 1/4/16 x 4 turns x 220): $(grep -c 'failed=0' $O) of 3 rungs clean; $(rungs $O) $(health $O $S); $(grep -a 'GPU MiB per rank at ready' $O | cut -c1-90); lending: $(grep -ah 'rig: expert lending' $S | tail -1 | sed 's/^.*rig: //' | cut -c1-90)"
fi
./ctl.sh stop > /dev/null 2>&1
st "pl97 [b104 $MODE] done"
