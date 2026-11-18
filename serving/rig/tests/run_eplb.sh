#!/usr/bin/env bash
# Online expert rebalancing (--enable-eplb --eplb-algorithm swap) must not change what the model computes.
#   run_eplb.sh TP TREE MODEL_SUFFIX [LENGTHS_WARM] [LENGTHS_PROBE]
# e.g. run_eplb.sh 4 /work/serving/wt-eplb -e128-real
# Launch A: EPLB on, rebalancing every 2 recorded prefill passes on the last 2 (rig gain threshold 0, so the
#   uniform routing of dummy weights still swaps). LENGTHS_WARM prompts drive the rebalances, then LENGTHS_PROBE
#   prompts are recorded. The shim writes the final placement.
# Launch B: no EPLB, --init-expert-location = A's final placement; the same LENGTHS_PROBE prompts.
# The probe prompts' final hidden states and DFlash aux states must be bit-identical between A and B: same
# weights in the same slots on every rank, same routing table. FLAGS pass through to both launches (for example
# "--enable-layernorm-sp"); PGM / CHUNK set the prefill graph ceiling and chunk size.
set -uo pipefail
TP=$1; TREE=$2; SUFFIX=$3
# The manager rebalances after recorded passes 3, 5, 7, ... (interval 2): 7 recorded passes here, and one more
# in PROBE, so every probe runs under the final placement.
WARM=${4:-5000,9000,5001,9001,5002,9002,5003}
PROBE=${5:-320,6000,1300}
RIG=/home/ubuntu/okc-work/serving/rig
NAME=eplb-tp$TP$SUFFIX${TAG:-}
OUT=$RIG/logs/$NAME
mkdir -p $OUT
cd $RIG
launch() {  # $1 = a | b, rest: extra env pairs and flags after "--"
  local kind=$1; shift
  ./ctl.sh stop > /dev/null 2>&1
  docker exec okc-serve rm -rf /work/serving/rig/hid/$NAME-$kind
  MODEL_SUFFIX=$SUFFIX LOAD_FORMAT=auto CHUNKED_PREFILL=${CHUNK:-8192} PREFILL_GRAPH_MAX=${PGM:-2048} RIG_SHARE_EXPERTS=0 \
    MAX_TOTAL_TOKENS=${MAX_TOTAL_TOKENS:-} RIG_MPS=${RIG_MPS:-0} LOG=/work/serving/rig/logs/$NAME/server-$kind.log \
    EXTRA_ENV="RIG_DUMP_HIDDEN=/work/serving/rig/hid/$NAME-$kind $EXTRA_ENV_KIND" \
    nohup ./launch.sh $TP 5 $TREE ${FLAGS:-} "$@" > /dev/null 2>&1 &
  sleep 40
  ./ctl.sh wait 30000 1500 || { echo "launch $kind failed"; tail -5 $OUT/server-$kind.log | cut -c1-300; exit 1; }
}
EXTRA_ENV_KIND="RIG_EPLB_MIN_GAIN_PERMILLE=${GAIN:-0} RIG_DUMP_PLACEMENT=/work/serving/rig/logs/$NAME/placement.json SGLANG_EXPERT_LOCATION_UPDATER_CANARY=${CANARY:-1}"
rm -f $OUT/placement.json
launch a --enable-eplb --eplb-algorithm swap --eplb-rebalance-num-iterations 2 --expert-distribution-recorder-buffer-size 2
docker exec okc-serve python3 /work/serving/rig/tests/sp_compare.py record /work/serving/rig/logs/$NAME/rec-a-warm.json --lengths $WARM 2>&1 | tail -2 | cut -c1-200
docker exec okc-serve python3 /work/serving/rig/tests/sp_compare.py record /work/serving/rig/logs/$NAME/rec-a.json --lengths $PROBE 2>&1 | tail -2 | cut -c1-200
echo "A: rebalances $(grep -c 'rebalance end' $OUT/server-a.log), updates: $(grep -o 'expert location update: .*' $OUT/server-a.log | tr '\n' ';' | cut -c1-300)"
echo "A: tracebacks $(grep -c Traceback $OUT/server-a.log)"
grep -o "\[EPLBManager\] rebalance end.*" $OUT/server-a.log | head -4
[[ -s $OUT/placement.json ]] || { echo "no placement written: no rebalance moved anything"; ./ctl.sh stop > /dev/null 2>&1; exit 1; }
EXTRA_ENV_KIND=""
launch b --init-expert-location /work/serving/rig/logs/$NAME/placement.json
docker exec okc-serve python3 /work/serving/rig/tests/sp_compare.py record /work/serving/rig/logs/$NAME/rec-b.json --lengths $PROBE 2>&1 | tail -2 | cut -c1-200
echo "B: tracebacks $(grep -c Traceback $OUT/server-b.log)"
./ctl.sh stop > /dev/null 2>&1
echo "=== A (after online rebalancing) vs B (static launch with A's final placement)"
python3 $RIG/tests/sp_compare.py diff $OUT/rec-a.json $OUT/rec-b.json
docker exec -i okc-serve python3 - /work/serving/rig/hid/$NAME-a /work/serving/rig/hid/$NAME-b <<'PY'
import glob, os, sys, torch
a_dir, b_dir = sys.argv[1:3]
def last(d, kind, n):
    files = sorted(glob.glob(os.path.join(d, f"{kind}-*.pt")), key=lambda p: int(p.rsplit("-", 1)[1][:-3]))
    return files[-n:]
nb = len(glob.glob(os.path.join(b_dir, "hs-*.pt")))
ok = True
for kind in ("hs", "aux"):
    for fa, fb in zip(last(a_dir, kind, nb), last(b_dir, kind, nb)):
        ta, tb = torch.load(fa), torch.load(fb)
        same = ta.shape == tb.shape and torch.equal(ta, tb)
        err = float((ta.float() - tb.float()).norm() / tb.float().norm()) if ta.shape == tb.shape else float("nan")
        ok &= same
        print(f"{os.path.basename(fa)} vs {os.path.basename(fb)} {tuple(ta.shape)}: {'bit-identical' if same else f'DIFFERENT rel {err:.3e}'}")
print("RESULT:", "PASS" if ok and nb else "FAIL")
PY
