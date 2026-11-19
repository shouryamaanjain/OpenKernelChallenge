#!/usr/bin/env bash
# b119 copy of rig/tests/judge_shape_repro.sh: target depth from NL (default 6), RUNGS may be empty (launch only, KEEP=1). The judge's scored-run shape on the rig (rig-only): one server, then rungs of 1 and 4 concurrent conversations of 13
# turns (first turn 74,160 / FIRST4 tokens, 753 new tokens per later turn, 220 output tokens), judge-like flags
# (16,384-token chunks, prefill graphs to 2,048 rows, SP from 4,096 rows). Written after the Nov 16 scored run of
# patch-U hung on the judge about 7 minutes after ready (its 32-user checks had passed).
#   judge_shape_repro.sh TREE [FLAGS...]    env KV (240000) FIRST1 (74160) FIRST4 (50000) RUNGS ("1 4") MODEL (-e128h64)
#                                           TURNS (13) PGM (2048: prefill graph rows) TP (4) CHUNK (16384) COLD (0)
set -uo pipefail
T=$1; shift
cd /home/ubuntu/okc-work/serving/rig
N=b119-shape-$(basename $T)${TAG:-}; OUT=logs/$N; mkdir -p $OUT
# Decode graphs must cover the largest rung: DFlash's sampler buffers are sized by the largest captured batch, and a
# larger decode batch fails in stage_sampling_params (stock behaviour; the judge captures 32 for 32 requests).
DEC=${DEC_MIN:-8}; for c in ${RUNGS:-1 4}; do (( c > DEC )) && DEC=$c; done
./ctl.sh stop > /dev/null 2>&1
# COLD=1: the server gets an empty cache home (as on the judge, where every start is cold), and the files that appear
# in it after ready are listed per rung: kernels compiled or first loaded while serving.
CH=""
if [[ ${COLD:-0} == 1 ]]; then
  CH=/tmp/coldhome-$N; docker exec okc-serve rm -rf $CH; docker exec okc-serve mkdir -p $CH
  # (torch.compile and CuTe DSL keep their caches under /tmp unless told otherwise)
  EXTRA_ENV="HOME=$CH XDG_CACHE_HOME=$CH/.cache TORCHINDUCTOR_CACHE_DIR=$CH/inductor CUTE_DSL_CACHE_DIR=$CH/cute ${EXTRA_ENV:-}"
fi
cache_files() { [[ -n $CH ]] && docker exec okc-serve bash -c "cd $CH && find . -type f | sort" > $OUT/cache-$1.txt; return 0; }
MODEL_SUFFIX=${MODEL:--e128h64} CHUNKED_PREFILL=${CHUNK:-16384} PREFILL_GRAPH_MAX=${PGM:-2048} MAX_TOTAL_TOKENS=${KV:-240000} \
  LOG=/work/serving/rig/logs/$N/server.log EXTRA_ENV="RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 ${EXTRA_ENV:-}" \
  nohup ./launch.sh ${TP:-4} ${NL:-6} $T --enable-layernorm-sp --min-free-slots-delay 12 --cuda-graph-max-bs-decode $DEC "$@" > /dev/null 2>&1 &
sleep 40
./ctl.sh wait 30000 ${READY_S:-1500} || { echo "launch failed"; grep -m3 "Error\|OutOfMemory" $OUT/server.log | cut -c1-300; exit 1; }
echo "GPU MiB per rank at ready: $(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tr '\n' ' ')| free $(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits) MiB"
cache_files ready; prev=ready
for c in ${RUNGS:-1 4}; do
  first=${FIRST1:-74160}; [[ $c -gt 1 ]] && first=${FIRST4:-50000}
  t0=$(date +%s)
  timeout ${RUNG_S:-1500} docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations $c --turns ${TURNS:-13} \
    --first-tokens $first --turn-tokens 753 --max-tokens 220 --timeout 600 --json /work/serving/rig/logs/$N/load-c$c.json > $OUT/load-c$c.out 2>&1
  rc=$?
  echo "rung $c users (first turn $first): exit $rc after $(( $(date +%s) - t0 ))s $( [[ $rc == 124 ]] && echo '-> HUNG' ) | $(grep 'requests ok' $OUT/load-c$c.out | cut -c1-80)"
  if [[ -n $CH ]]; then
    cache_files c$c
    echo "  new cache files during the $c-user rung: $(comm -13 $OUT/cache-$prev.txt $OUT/cache-c$c.txt | wc -l): $(comm -13 $OUT/cache-$prev.txt $OUT/cache-c$c.txt | sed 's|^\./||' | cut -c1-110 | head -12 | tr '\n' ' ')"
    prev=c$c
  fi
  grep -q "Traceback\|OutOfMemory" $OUT/server.log && { echo "server error: $(grep -m2 'OutOfMemoryError\|Error:' $OUT/server.log | cut -c1-260)"; break; }
  [[ $rc == 124 ]] && break
done
echo "prefill batch sizes seen (new tokens): $(grep -o '#new-token: [0-9]*' $OUT/server.log | awk '{print $2}' | sort -n | uniq -c | awk '{printf "%sx%s ", $1, $2}' | cut -c1-900)"
echo "lending log: $(grep -h 'rig: expert lending' $OUT/server.log | tail -1 | cut -c1-160)"
echo "tracebacks: $(grep -c Traceback $OUT/server.log)"
[[ ${KEEP:-0} == 1 ]] || ./ctl.sh stop > /dev/null 2>&1
echo "SHAPE REPRO $N done $(date -u +%T)"
