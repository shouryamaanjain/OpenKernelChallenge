#!/usr/bin/env bash
# b119 L2 (run inside rig/gpu_slot.sh; rig-only, function only): research/b110/r1_rung.sh's shape on the candidate,
# ONE replica row, layout D at the rig's scale (9,216-row passes as three staggered 3,072-row parts), lending + pull,
# the tree's own defaults (lookup on), 60,000-token pool, TP4, real-like weights. Two slots of < 30 min each:
#   rung_cand.sh rungs [TREE]   launch, rungs of 1 / 4 / 16 conversations x 4 turns x 220 tokens, stop   (~17 min)
#   rung_cand.sh soak  [TREE]   launch, 6 soak rounds (4 conversations x 3 turns x 64 tokens, REAL acceptance), stop
#                                                                                                          (~21 min)
# Env: NL (5: the depth of b110's snap-PL9q12 figures, ready 16,188 MiB per rank with one row), EXTRA (more env).
# Want: every request ok, 0 hung, 0 exceptions, 0 OOM, 0 tracebacks. Memory: MiB per rank at ready (compare with
# b110's 16,188 for snap-PL9q12, same flags and depth: the lookup history table should add < 10 MiB) and the peak of
# a 5-second nvidia-smi poll over the slot.
MODE=${1:?rungs or soak}; T=${2:-/work/serving/research/b119/tree-cand}
cd /home/ubuntu/okc-work/serving/rig
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
export RIG_LAZY=1
./ctl.sh stop > /dev/null 2>&1 || true
TG=$MODE; N=b119-shape-$(basename $T)-$TG; O=logs/$N.out; S=logs/$N/server.log; mkdir -p logs/$N
poll() { while :; do nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tail -4 | tr '\n' ' '; echo; sleep 5; done; }
poll > logs/$N/mem-poll.txt 2>&1 &
POLL=$!
peak() { awk '{for (i = 1; i <= NF; i++) if ($i > m[i]) m[i] = $i} END {for (i = 1; i <= 4; i++) printf "%s ", m[i]}' logs/$N/mem-poll.txt; }
RUNGS_ARG="1 4 16"; [[ $MODE == soak || $MODE == x16 || $MODE == x32 ]] && RUNGS_ARG=" "
# x16 / x32 (L2x): substitution firing under concurrency: simulated acceptance (the gate fires on most steps), the chat
# route (agentic_load), 16 / 32 conversations x 3 turns x 64 tokens with short first turns, a new seed per round
# (request slots reused, the ring reseeded under load), rounds until ~24 minutes have passed.
XCONV=16; [[ $MODE == x32 ]] && XCONV=32
KVX=60000; [[ $MODE == x16 ]] && KVX=110000; [[ $MODE == x32 ]] && KVX=150000
# Rungs keep the rig's simulated acceptance (comparable with b110; a fixed reply token is the lookup's worst case,
# periodic text); the soak runs with REAL acceptance and 64-token replies (one verify step per token on the rig's
# random drafter, ~1 s a step: 160 would not fit a 30-minute slot).
ACC=4.05; SOAK_TOKENS=160  # x16 / x32 keep 4.05 (simulated)
[[ $MODE == soak ]] && { ACC=""; SOAK_TOKENS=${SOAK_TOKENS_REAL:-64}; }
# Every rank dumps its draft block at every verify step (research/b119/shim; checked after the run): with the rungs'
# simulated acceptance (fixed token 100) the replies are periodic, so the lookup's substitutions do fire there.
DD=/work/serving/rig/kv/$N-drafts
docker exec okc-serve rm -rf $DD
SHIM="PYTHONPATH=/work/serving/research/b119/shim:$T/python B119_DRAFTS=$DD"
DEC_MIN=8; [[ $MODE == x16 || $MODE == x32 ]] && DEC_MIN=32
DEC_MIN=$DEC_MIN ACC_LEN=$ACC NL=${NL:-5} LOAD_FORMAT=auto TAG=-$TG KEEP=1 MODEL=-e128-real KV=$KVX PGM=640 FIRST1=12000 FIRST4=2500 TURNS=4 RUNGS="$RUNGS_ARG" CHUNK=9216 NO_HICACHE=1 RUNG_S=2400 \
  EXTRA_ENV="RIG_LOG_PIPELINE=1 RIG_LOG_TRIM=1 RIG_LOG_REPLICAS=1 RIG_MIN_PART_TOKENS=2048 RIG_LEND_MIN_TOKENS=1024 RIG_SORT_BF16_MIN=1024 RIG_SORT_BF16_BLOCK=2048 RIG_BF16_RANDOM=1 RIG_LOG_SORTED=1 $SHIM ${EXTRA:-}" \
  bash /home/ubuntu/okc-work/serving/research/b119/shape.sh $T --layernorm-sp-lend-experts --max-prefill-tokens 9216 --layernorm-sp-pipeline-part-tokens 3072 --layernorm-sp-pipeline-pull \
  --layernorm-sp-expert-replicas 1 > $O 2>&1
ready=$(grep -o 'GPU MiB per rank at ready: [0-9 ]*' $O | head -1)
if [[ $MODE == rungs ]]; then
  probe=$(timeout 600 docker exec okc-serve python3 /work/serving/research/b119/gen_probe.py $DD 2>&1 | tail -1)
  st "b119-L2-rungs $(basename $T) ONE replica row, NL=${NL:-5} -e128-real, layout D at rig scale, lending + pull, rungs 1/4/16 x 4 turns x 220: $(grep -c 'failed=0' $O) of 3 rungs clean; $(grep '^rung' $O | sed 's/ (first turn [0-9]*)//' | cut -c1-90 | tr '\n' ';') hung $(grep -c 'HUNG\|timed out' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); tracebacks $(grep -ac Traceback $S); $ready (b110 snap-PL9q12 same flags: 16188); peak MiB per rank (5 s poll) $(peak); $(grep -o 'ready after [0-9]*s' $O | head -1); $probe"
elif [[ $MODE == x16 || $MODE == x32 ]]; then
  mem() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tail -4 | tr '\n' ' '; }
  ok=0; n=0; t_start=$(date +%s)
  want=$((XCONV * 3))
  for seed in $(seq 4000 4099); do
    (( $(date +%s) - t_start > ${X_BUDGET_S:-1440} )) && break
    t0=$(date +%s)
    timeout 900 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations $XCONV --turns 3 --first-tokens 1000-3000 \
      --turn-tokens 753 --max-tokens 64 --timeout 800 --seed $seed --json /work/serving/rig/logs/$N/load-s$seed.json > logs/$N/load-s$seed.out 2>&1
    rc=$?
    n=$((n + 1))
    echo "round seed $seed: exit $rc after $(( $(date +%s) - t0 ))s $( [[ $rc == 124 ]] && echo '-> HUNG' ) | $(grep 'requests ok' logs/$N/load-s$seed.out | cut -c1-60) | MiB $(mem)" >> $O
    grep -q "ok=$want failed=0" logs/$N/load-s$seed.out && ok=$((ok + 1))
    grep -aq "Traceback\|OutOfMemory" $S && break
    [[ $rc == 124 ]] && break
  done
  st "b119-L2x $(basename $T) $XCONV conversations x 3 turns x 64 tokens, SIMULATED acceptance (substitution firing), chat route, ONE replica row: $ok of $n rounds clean ($want requests each); hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); tracebacks $(grep -ac Traceback $S); $ready; peak MiB per rank (5 s poll) $(peak); per round MiB: $(grep -o 'MiB [0-9 ]*' $O | tr '\n' ';')"
else
  mem() { nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tr '\n' ' '; }
  ok=0
  for seed in 3000 3001 3002 3003 3004 3005; do
    t0=$(date +%s)
    timeout 1500 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 4 --turns 3 --first-tokens 5000-25000 \
      --turn-tokens 753 --max-tokens $SOAK_TOKENS --timeout 900 --seed $seed --json /work/serving/rig/logs/$N/load-s$seed.json > logs/$N/load-s$seed.out 2>&1
    rc=$?
    echo "round seed $seed: exit $rc after $(( $(date +%s) - t0 ))s $( [[ $rc == 124 ]] && echo '-> HUNG' ) | $(grep 'requests ok' logs/$N/load-s$seed.out | cut -c1-60) | MiB $(mem)" >> $O
    grep -q "ok=12 failed=0" logs/$N/load-s$seed.out && ok=$((ok + 1))
    grep -aq "Traceback\|OutOfMemory" $S && break
    [[ $rc == 124 ]] && break
  done
  st "b119-L2-soak $(basename $T) ONE replica row soak (REAL acceptance, $SOAK_TOKENS-token replies): $ok of 6 rounds clean; hung $(grep -c 'HUNG' $O); exceptions $(grep -ac 'Scheduler hit an exception' $S); OOM $(grep -ac OutOfMemory $S); tracebacks $(grep -ac Traceback $S); $ready; peak MiB per rank (5 s poll) $(peak); per round: $(grep -o 'MiB [0-9 ]*' $O | tr '\n' ';')"
fi
./ctl.sh stop > /dev/null 2>&1
kill $POLL 2> /dev/null
ranks=$(docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 /work/serving/research/b119/lookup_steps.py ranks $DD 2>&1 | tail -4 | tr '\n' ' ')
subs=$(docker exec -e CUDA_VISIBLE_DEVICES= okc-serve python3 -c "
import sys
sys.argv = ['x']
src = open('/work/serving/research/b119/lookup_steps.py').read().split('ap = argparse.ArgumentParser()')[0]
ns = {}; exec(src, ns)
st = ns['read_bin']('$DD/rank0.bin')
rows = [r for s in st for r in s.reshape(-1, 8)]
fixed = sum(1 for r in rows if (r[1:] == 100).all())
print(f'{len(st)} steps, {len(rows)} verify rows, rows whose 7 proposals are all 100 (fixed-token run: substituted) {fixed}')" 2>&1 | tail -1)
st "b119-L2-$MODE per-rank proposals (lookup on): $ranks | $subs"
st "b119-L2-$MODE done"
