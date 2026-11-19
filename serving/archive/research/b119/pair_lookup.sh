#!/usr/bin/env bash
# b119 L1 / L1b (rig-only). One server per GPU slot (each < 30 min), then a CPU comparison:
#   pair_lookup.sh record a|b|c|d [CAND_TREE]     (inside rig/gpu_slot.sh; ~13-16 min each)
#   pair_lookup.sh compare [CAND_TREE]            (CPU, ~3 min)
# a = snap-PL9q12 (reference); b = candidate with SGLANG_OPT_DFLASH_LOOKUP=0 (must be a strict no-op against a);
# c = candidate as shipped (lookup on); d (only if c's answers differ from a's) = candidate with lookup off and a
# DIFFERENT drafter (no RIG_SEED_DRAFT: other proposals, other acceptance pattern), to tell near-ties from bugs.
# 6-layer real-like NVFP4 model (-e128-real), TP4, lending + pull, ONE replica row, 9,216-row passes as 3 x 3,072
# (last part >= 2,048 rows). Recorded per server: rank 0's KV writes of 64+ rows (RIG_DUMP_KV, target + draft pools),
# EVERY rank's draft block at every verify step (research/b119/shim, B119_DRAFTS), and research/b119/lookup_client.py
# (greedy calls with per-token top-2 logprobs; prompts kept; verify steps attributed to calls). Real acceptance:
# no SGLANG_SIMULATE_ACC_LEN (ACC_LEN="").
set -uo pipefail
MODE=${1:?record or compare}
S=/home/ubuntu/okc-work/serving; RIG=$S/rig; W=/work/serving/rig; B=/work/serving/research/b119
# e / f: like b / c on the 6-layer DUMMY-weight model (-e128, load format dummy) with the client's --short list: the
# real-like model's greedy replies never repeat a 12-token stretch, so lookup cannot fire there; a dummy model's
# replies may (records go to rig/logs/b119-pairdum).
NAME=b119-pair
[[ ${2:-} == e || ${2:-} == f || ${PAIR_DUMMY:-0} == 1 ]] && NAME=b119-pairdum
# s / t: candidate with the lookup on / off under the rig's SIMULATED acceptance (fixed token 100: periodic replies,
# so substitutions fire), real-like model, client --sim (records go to rig/logs/b119-pairsim).
[[ ${2:-} == s || ${2:-} == t || ${PAIR_SIM:-0} == 1 ]] && NAME=b119-pairsim
OUT=$RIG/logs/$NAME; mkdir -p $OUT
st() { echo "$1 $(date -u +%T)" >> $RIG/logs/chain-pl.status; }
if [[ $MODE == record ]]; then
  kind=${2:?a, b, c or d}; CAND=${3:-$B/tree-cand}
  case $kind in a) tree=/work/serving/snap-PL9q12 ;; *) tree=$CAND ;; esac
  extra=""
  [[ $kind == b || $kind == d || $kind == e || $kind == t ]] && extra="SGLANG_OPT_DFLASH_LOOKUP=0"
  model=-e128-real; loadf=auto; cargs=""
  [[ $kind == e || $kind == f ]] && { model=-e128; loadf=dummy; cargs="--short"; }
  acc=""; [[ $kind == s || $kind == t ]] && { cargs="--sim"; acc=4.05; }
  seed="RIG_SEED_DRAFT=1"; [[ $kind == d ]] && seed=""
  cd $RIG
  export RIG_LAZY=1
  ./ctl.sh stop > /dev/null 2>&1
  docker exec okc-serve rm -rf $W/kv/$NAME-$kind $W/kv/$NAME-$kind-drafts
  FLAGS="--layernorm-sp-lend-experts --layernorm-sp-pipeline-part-tokens 3072 --layernorm-sp-pipeline-pull --layernorm-sp-expert-replicas 1"
  ENVB="PYTHONPATH=$B/shim:$tree/python B119_DRAFTS=$W/kv/$NAME-$kind-drafts RIG_DUMP_KV=$W/kv/$NAME-$kind RIG_LEND_MIN_ROUTES=1 RIG_LOG_LENDING=1 RIG_LEND_MIN_TOKENS=1024 $seed RIG_MIN_PART_TOKENS=2048 RIG_LOG_PIPELINE=1 RIG_LOG_REPLICAS=1 $extra"
  t0=$(date +%s)
  # ACC_LEN="": real acceptance (launch.sh otherwise exports SGLANG_SIMULATE_ACC_LEN=4.05, which fakes accepted
  # tokens: replies become a fixed token and the drafts, lookup included, decide nothing).
  ACC_LEN=$acc MODEL_SUFFIX=$model LOAD_FORMAT=$loadf RIG_SHARE_EXPERTS=0 CHUNKED_PREFILL=9216 PREFILL_GRAPH_MAX=640 \
    MAX_TOTAL_TOKENS=60000 LOG=$W/logs/$NAME/server-$kind.log EXTRA_ENV="$ENVB" \
    nohup ./launch.sh 4 6 $tree --enable-layernorm-sp --layernorm-sp-min-tokens 1024 --max-prefill-tokens 9216 $FLAGS > /dev/null 2>&1 &
  sleep 40
  (while :; do nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tail -4 | tr '\n' ' '; echo; sleep 5; done) > $OUT/mem-$kind.txt 2>&1 &
  POLL=$!
  peak() { awk '{for (i = 1; i <= NF; i++) if ($i > m[i]) m[i] = $i} END {for (i = 1; i <= 4; i++) printf "%s ", m[i]}' $OUT/mem-$kind.txt; }
  if ! ./ctl.sh wait 30000 1500; then
    kill $POLL 2> /dev/null
    echo "launch $kind failed"; tail -5 $OUT/server-$kind.log | cut -c1-300
    grep -a -m1 -A40 Traceback $OUT/server-$kind.log > $OUT/traceback-$kind.txt
    st "b119-L1 record $kind: LAUNCH FAILED after $(( $(date +%s) - t0 ))s; first traceback (40 lines) in rig/logs/$NAME/traceback-$kind.txt: $(head -40 $OUT/traceback-$kind.txt | tail -3 | tr '\n' ' ' | cut -c1-300)"
    ./ctl.sh stop > /dev/null 2>&1; exit 1
  fi
  ready_s=$(( $(date +%s) - t0 ))
  ready_mib=$(nvidia-smi --query-compute-apps=used_memory --format=csv,noheader,nounits | sort -n | tail -4 | tr '\n' ' ')
  echo "$kind ($tree, ${extra:-lookup default}, ${seed:-dummy drafter}): ready after ${ready_s}s; MiB per rank at ready $ready_mib"
  timeout 1500 docker exec okc-serve python3 $B/lookup_client.py record $W/logs/$NAME/rec-$kind.json --drafts $W/kv/$NAME-$kind-drafts $cargs 2>&1 | cut -c1-160
  rc=${PIPESTATUS[0]}
  S_=$OUT/server-$kind.log
  tb_before_stop=$(grep -ac Traceback $S_)
  [[ $tb_before_stop -gt 0 ]] && grep -a -m1 -A40 Traceback $S_ > $OUT/traceback-$kind.txt
  ./ctl.sh stop > /dev/null 2>&1
  kill $POLL 2> /dev/null
  st "b119-L1 record $kind ($(basename $tree) ${extra}): client exit $rc after $(( $(date +%s) - t0 ))s; ready after ${ready_s}s, MiB per rank at ready $ready_mib, peak (5 s poll) $(peak); tracebacks before stop $tb_before_stop; exceptions $(grep -ac 'Scheduler hit an exception' $S_); OOM $(grep -ac OutOfMemory $S_); calls recorded $(python3 -c "import json; d = json.load(open('$OUT/rec-$kind.json')); print(len(d['calls']), 'complete' if d.get('complete') else 'INCOMPLETE')" 2> /dev/null); KV writes $(docker exec okc-serve bash -c "ls $W/kv/$NAME-$kind 2> /dev/null | wc -l")"
  exit $rc
fi
# compare (CPU)
CAND=${2:-$B/tree-cand}
K=$S/research/b119/tree-cand/python/sglang/kernels/ops/speculative/dflash.py
[[ $CAND != $B/tree-cand ]] && K=${CAND/\/work\//\/home\/ubuntu\/okc-work\/}/python/sglang/kernels/ops/speculative/dflash.py
read NMIN WIN < <(python3 -c "
import re, sys
t = open(sys.argv[1]).read()
v = {n: eval(re.search(r'^' + n + r'\s*=\s*(.+)$', t, re.M).group(1).split('#')[0]) for n in ('N_MIN', 'W')}
print(v['N_MIN'], v['W'])" $K 2> /dev/null || echo "16 131072")
X="docker exec -e CUDA_VISIBLE_DEVICES= okc-serve"
{
for kind in a b c d; do
  [[ -f $OUT/rec-$kind.json ]] || continue
  echo "=== $kind: per-rank proposals (L1b)"
  $X python3 $B/lookup_steps.py ranks $W/kv/$NAME-$kind-drafts
  echo "=== $kind: verify steps per call (N_MIN $NMIN, W $WIN)"
  $X python3 $B/lookup_steps.py steps $W/logs/$NAME/rec-$kind.json $W/kv/$NAME-$kind-drafts --nmin $NMIN --window $WIN
done
for kind in b c d; do
  [[ -f $OUT/rec-$kind.json && -f $OUT/rec-a.json ]] || continue
  echo "=== $kind against a"
  # a was recorded before the chat twins (H1, H2) joined the list: compare the writes a made (the first n of the
  # other run's, which runs the same calls first) and report the rest.
  na=$(docker exec okc-serve bash -c "ls $W/kv/$NAME-a | wc -l"); nk=$(docker exec okc-serve bash -c "ls $W/kv/$NAME-$kind | wc -l")
  docker exec okc-serve bash -c "rm -rf $W/kv/$NAME-$kind-firstA && mkdir -p $W/kv/$NAME-$kind-firstA && cd $W/kv/$NAME-$kind && ls | sort | head -$na | while read f; do ln -s $W/kv/$NAME-$kind/\$f $W/kv/$NAME-$kind-firstA/\$f; done"
  echo "--- KV writes (target + draft pools, rank 0, writes of 64+ rows): a's $na writes against $kind's first $na (of $nk), by content (slot-independent)"
  $X python3 $B/cmp_kv_content.py $W/kv/$NAME-a $W/kv/$NAME-$kind-firstA
  if [[ $kind == b ]]; then
    echo "--- KV writes by (layer, slot) (b must also land in the same slots)"
    $X python3 $W/tests/cmp_kv.py $W/kv/$NAME-a $W/kv/$NAME-$kind-firstA
  fi
  echo "--- answers (token ids, per-token logprobs)"
  $X python3 $B/lookup_client.py diff $W/logs/$NAME/rec-a.json $W/logs/$NAME/rec-$kind.json --tag "a vs $kind"
  echo "--- rank-0 proposals at every verify step"
  $X python3 $B/lookup_steps.py same $W/kv/$NAME-a-drafts $W/kv/$NAME-$kind-drafts
done
if [[ -f $OUT/rec-b.json && -f $OUT/rec-c.json ]]; then
  echo "=== answers c against b (includes V1 / V2, which a does not have)"
  $X python3 $B/lookup_client.py diff $W/logs/$NAME/rec-b.json $W/logs/$NAME/rec-c.json --tag "b vs c"
  echo "=== twins: chat route (H1, H2) against /generate, V3 (stop string) against V3n"
  for k in a b c; do [[ -f $OUT/rec-$k.json ]] && python3 $S/research/b119/twins.py $OUT/rec-$k.json $k; done
  echo "=== substitutions: c against the walk-only run b at the same reply positions (lower bound)"
  $X python3 $B/lookup_steps.py subst $W/logs/$NAME/rec-c.json $W/kv/$NAME-c-drafts $W/logs/$NAME/rec-b.json $W/kv/$NAME-b-drafts --nmin $NMIN --window $WIN
fi
if [[ -f $OUT/rec-e.json || -f $OUT/rec-f.json ]]; then
  for kind in e f; do
    [[ -f $OUT/rec-$kind.json ]] || continue
    echo "=== $kind (dummy weights): per-rank proposals (L1b)"
    $X python3 $B/lookup_steps.py ranks $W/kv/$NAME-$kind-drafts
    echo "=== $kind (dummy weights): verify steps per call"
    $X python3 $B/lookup_steps.py steps $W/logs/$NAME/rec-$kind.json $W/kv/$NAME-$kind-drafts --nmin $NMIN --window $WIN
  done
  if [[ -f $OUT/rec-e.json && -f $OUT/rec-f.json ]]; then
    echo "=== f against e (dummy weights, lookup on against off)"
    $X python3 $B/cmp_kv_content.py $W/kv/$NAME-e $W/kv/$NAME-f
    $X python3 $B/lookup_client.py diff $W/logs/$NAME/rec-e.json $W/logs/$NAME/rec-f.json --tag "e vs f"
    $X python3 $B/lookup_steps.py subst $W/logs/$NAME/rec-f.json $W/kv/$NAME-f-drafts $W/logs/$NAME/rec-e.json $W/kv/$NAME-e-drafts --nmin $NMIN --window $WIN
    for k in e f; do python3 $S/research/b119/twins.py $OUT/rec-$k.json $k; done
  fi
fi
if [[ -f $OUT/rec-s.json ]]; then
  for kind in s t; do
    [[ -f $OUT/rec-$kind.json ]] || continue
    echo "=== $kind (simulated acceptance): per-rank proposals"
    $X python3 $B/lookup_steps.py ranks $W/kv/$NAME-$kind-drafts
  done
  echo "=== s (lookup on) against t (lookup off), simulated acceptance"
  if [[ -f $OUT/rec-t.json ]]; then
    $X python3 $B/sim_steps.py $W/logs/$NAME/rec-s.json $W/kv/$NAME-s-drafts $W/logs/$NAME/rec-t.json $W/kv/$NAME-t-drafts
  else
    $X python3 $B/sim_steps.py $W/logs/$NAME/rec-s.json $W/kv/$NAME-s-drafts
  fi
  for k in s t; do [[ -f $OUT/rec-$k.json ]] && python3 $S/research/b119/twins.py $OUT/rec-$k.json $k; done
fi
echo "COMPARE done $(date -u +%T)"
} 2>&1 | tee $OUT/compare.out
st "b119-L1 compare: $(grep -E 'RANKS|TOTAL|KV PAIR|KV CONTENT|LOOKUP ANSWERS|^STEPS|^SUBST TOTAL|EQUAL|DIFFER|failed|^=== . against' $OUT/compare.out | tr '\n' ';' | cut -c1-900)"
