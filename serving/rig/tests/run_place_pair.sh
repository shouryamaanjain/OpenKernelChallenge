#!/usr/bin/env bash
# A static expert placement must not change what the model computes: launch the same real-loader rig
# model without --init-expert-location, with the identity placement and with a random one, record
# fixed prompts for each (tests/sp_compare.py) and diff them against the first launch. KINDS picks the launches
# (default "none identity random"; also swap and intra): swap must be bit-identical at 2 ranks, and the weight
# fingerprints (RIG_DUMP_EXPERT_SUMS, tests/expert_sums_diff.py) must be in placement order for every kind.
#   run_place_pair.sh TP TREE MODEL_SUFFIX NUM_EXPERTS [LENGTHS]
# e.g. run_place_pair.sh 1 /work/serving/wt-place -rank32-real 32 300,5000,3x1500
# KINDS may include "file" (PLACEMENT_FILE=<json>, a shipped placement; rows beyond the model's depth are unused).
# LAUNCH_FLAGS / MAX_TOTAL_TOKENS pass through to launch.sh (8 ranks on one card need small pools and graphs).
set -uo pipefail
TP=$1; TREE=$2; SUFFIX=$3; NEXP=$4; LENGTHS=${5:-300,5000,3x1500}
RIG=/home/ubuntu/okc-work/serving/rig
OUT=$RIG/logs/place-tp$TP$SUFFIX
mkdir -p $OUT
placement() {  # $1 = identity | random | swap (rotate whole ranks: exact with 2 ranks) | intra (shuffle inside each rank)
  python3 - "$1" "$NEXP" "$TP" <<'PY'
import json, random, sys
kind, n, tp = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
rng = random.Random(7)
per = n // tp
rows = []
for layer in range(5):
    row = list(range(n))
    if kind == "random":
        rng.shuffle(row)
    elif kind == "swap":
        row = row[per:] + row[:per]
    elif kind == "intra":
        row = [e for r in range(tp) for e in rng.sample(row[r * per : (r + 1) * per], per)]
    rows.append(row)
print(json.dumps({"physical_to_logical_map": rows}, separators=(",", ":")))
PY
}
cd $RIG
for kind in ${KINDS:-none identity random}; do
  ./ctl.sh stop > /dev/null 2>&1
  extra=()
  docker exec okc-serve rm -rf /work/serving/rig/hid/place-tp$TP$SUFFIX-$kind
  if [[ $kind == file ]]; then  # PLACEMENT_FILE: a placement JSON as shipped (host path under rig/ or the tree)
    cp "$PLACEMENT_FILE" $OUT/placement-file.json
    extra=(--init-expert-location /work/serving/rig/logs/place-tp$TP$SUFFIX/placement-file.json)
  else
    [[ $kind != none ]] && extra=(--init-expert-location "$(placement $kind)")
    placement $kind > $OUT/placement-$kind.json
  fi
  MODEL_SUFFIX=$SUFFIX LOAD_FORMAT=auto CHUNKED_PREFILL=${CHUNKED_PREFILL:-16384} LOG=/work/serving/rig/logs/place-tp$TP$SUFFIX/server-$kind.log \
    MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-} RIG_SHARE_EXPERTS=0 EXTRA_ENV="RIG_DUMP_HIDDEN=/work/serving/rig/hid/place-tp$TP$SUFFIX-$kind RIG_DUMP_EXPERT_SUMS=/work/serving/rig/hid/place-tp$TP$SUFFIX-$kind/sums" nohup ./launch.sh $TP 5 $TREE "${extra[@]}" ${LAUNCH_FLAGS:-} > $OUT/launch-$kind.out 2>&1 &
  sleep 40
  if ! ./ctl.sh wait 30000 1500; then echo "launch $kind failed"; tail -5 $OUT/server-$kind.log | cut -c1-300; exit 1; fi
  docker exec okc-serve python3 /work/serving/rig/tests/sp_compare.py record /work/serving/rig/logs/place-tp$TP$SUFFIX/rec-$kind.json --lengths $LENGTHS 2>&1 | tail -4 | cut -c1-200
  grep -c "Traceback" $OUT/server-$kind.log
done
./ctl.sh stop > /dev/null 2>&1
for kind in ${KINDS:-none identity random}; do
  [[ $kind == none ]] && continue
  echo "=== none vs $kind"
  python3 $RIG/tests/sp_compare.py diff $OUT/rec-none.json $OUT/rec-$kind.json
  docker exec okc-serve python3 /work/serving/rig/tests/expert_sums_diff.py /work/serving/rig/hid/place-tp$TP$SUFFIX-none/sums /work/serving/rig/hid/place-tp$TP$SUFFIX-$kind/sums /work/serving/rig/logs/place-tp$TP$SUFFIX/placement-$kind.json
  docker exec okc-serve python3 /work/serving/rig/tests/hidden_diff.py /work/serving/rig/hid/place-tp$TP$SUFFIX-none /work/serving/rig/hid/place-tp$TP$SUFFIX-$kind --shards 1
done
