#!/usr/bin/env bash
# Does torch's allocator cache grow under a varied multi-user load? (rig-only; written Nov 17 after the scored run of
# patch-PL5 read +13.5 GB over stock on the judge while every rig run, with uniform passes, kept the cache flat.)
# Four ranks of model -e128h64 (each rank = one judge rank's shapes; SP refuses two ranks), at HALF the judge's pass
# size so that the card keeps ~6 GiB of head-room per rank: 16,384-row passes (pipelined as two 8,192-row parts with
# --layernorm-sp-pipeline-min-tokens 16384), then rungs of conversations with spread prompt lengths and staggered
# starts, so eager SP passes of every size between 4,096 and 16,384 rows occur. Shim RIG_SEG_MAP=1 logs the allocator
# map after every such pass. A rank that runs out of memory here may only have lost the race for the shared card.
#   varied_mem.sh TREE TAG [FLAGS...]
#     env PLAN ("c:first:turns:turn_tokens:stagger ..."), KV (110000), TP (4), MODEL (-e128h64), PGM (640),
#         CHUNK (16384), EXTRA_ENV, RUNG_S (2400), KEEP (0)
set -uo pipefail
T=$1; TAG=$2; shift 2
cd /home/ubuntu/okc-work/serving/rig
N=varied-$(basename $T)-$TAG; OUT=logs/$N; mkdir -p $OUT
PLAN=${PLAN:-"1:40000:4:753:0 4:4000-16000:5:1500:2 10:2000-7000:5:900:1 16:1500-4000:5:700:0.5 4:9000-16500:4:1800:3"}
DEC=8; for r in $PLAN; do c=${r%%:*}; (( c > DEC )) && DEC=$c; done
./ctl.sh stop > /dev/null 2>&1
MODEL_SUFFIX=${MODEL:--e128h64} CHUNKED_PREFILL=${CHUNK:-16384} PREFILL_GRAPH_MAX=${PGM:-640} MAX_TOTAL_TOKENS=${KV:-110000} \
  LOG=/work/serving/rig/logs/$N/server.log EXTRA_ENV="RIG_LEND_MIN_ROUTES=1 RIG_SEG_MAP=1 ${EXTRA_ENV:-}" \
  nohup ./launch.sh ${TP:-4} 5 $T --enable-layernorm-sp --min-free-slots-delay 12 --cuda-graph-max-bs-decode $DEC \
  --max-prefill-tokens ${CHUNK:-16384} "$@" > /dev/null 2>&1 &
sleep 40
./ctl.sh wait 30000 ${READY_S:-1500} || { echo "launch failed"; grep -m3 "Error\|OutOfMemory" $OUT/server.log | cut -c1-300; exit 1; }
echo "GPU MiB per rank at ready: $(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tr '\n' ' ')| free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) MiB"
i=0
for r in $PLAN; do
  i=$((i + 1)); IFS=: read -r c first turns tt stagger <<< "$r"
  t0=$(date +%s)
  timeout ${RUNG_S:-2400} docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations $c --turns $turns \
    --first-tokens $first --turn-tokens $tt --max-tokens 220 --stagger $stagger --seed $((100 + i)) --timeout 900 \
    --json /work/serving/rig/logs/$N/load-$i.json > $OUT/load-$i.out 2>&1
  rc=$?
  echo "rung $i ($r): exit $rc after $(( $(date +%s) - t0 ))s | $(grep 'requests ok' $OUT/load-$i.out | cut -c1-80) | GPU MiB per rank $(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tr '\n' ' ')| seg-map passes so far $(( $(grep -c 'rig: seg map' $OUT/server.log) / ${TP:-4} ))"
  grep -q "Traceback\|OutOfMemory" $OUT/server.log && { echo "server error: $(grep -m2 'OutOfMemoryError\|Error:' $OUT/server.log | cut -c1-260)"; break; }
  [[ $rc == 124 ]] && break
done
echo "prefill batch sizes seen (new tokens): $(grep -o '#new-token: [0-9]*' $OUT/server.log | awk '{print $2}' | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}' | cut -c1-1200)"
echo "tracebacks: $(grep -c Traceback $OUT/server.log)"
[[ ${KEEP:-0} == 1 ]] || ./ctl.sh stop > /dev/null 2>&1
echo "VARIED MEM $N done $(date -u +%T)"
