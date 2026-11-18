#!/usr/bin/env bash
# Queue 40b (after pl40): runs a and b of queue pl40 again (their shim hook was not installed: the shim's import
# hook was set up before the new switch registered; fixed Nov 17 14:50). Original header:
# Queue 40 (after pl36): how does the reserved-but-unreleasable memory scale with the number of layers and with
# the loader? (The judge has 62 layers; the rig's 4-rank runs have 5 and read 0.17-0.4 GiB. If it grows per layer,
# tonight's bound trips in every pass.) One rank (TP1) of the 32-expert model = one judge rank's shapes, prefill
# graphs to 2,048 rows as on the judge, one 3,000-token prompt = the first eager pass; shim RIG_GAP_LOG=1.
#   a. 5 layers, dummy weights   b. 5 layers, real-format checkpoint (the judge's loader)   c. 20 layers, dummy
cd /home/ubuntu/okc-work/serving/rig
T=/work/serving/snap-PL9p
st() { echo "$1 $(date -u +%T)" >> logs/chain-pl.status; }
until grep -q "queue pl40 done" logs/chain-pl.status 2> /dev/null; do sleep 20; done
./ctl.sh stop > /dev/null 2>&1 || true
one() {  # tag layers suffix load_format
  local tag=$1 nl=$2 suf=$3 lf=$4 log=logs/gap-$1.log
  ./ctl.sh stop > /dev/null 2>&1
  MODEL_SUFFIX=$suf LOAD_FORMAT=$lf PREFILL_GRAPH_MAX=2048 CHUNKED_PREFILL=16384 MAX_TOTAL_TOKENS=60000 LOG=/work/serving/rig/$log EXTRA_ENV="RIG_GAP_LOG=1" RIG_LAZY=1 \
    nohup ./launch.sh 1 $nl $T > /dev/null 2>&1 &
  sleep 30
  ./ctl.sh wait 30000 1500 || { st "pl40-$tag ($nl layers, $suf, $lf): launch failed: $(grep -m1 'Error\|OutOfMemory' $log | cut -c1-200)"; return; }
  timeout 600 docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations 1 --turns 1 --first-tokens 3000 --turn-tokens 753 --max-tokens 16 --timeout 300 > logs/gap-$tag.out 2>&1
  st "pl40-$tag ($nl layers, $suf, load $lf): $(grep -h 'rig: gap at the first eager pass' $log | tail -1 | sed 's/^.*rig: gap/gap/' | cut -c1-330) | $(grep -h 'Capture target prefill CUDA graph end' $log | tail -1 | grep -o 'mem usage=[0-9.]* GB') | $(grep -c 'requests ok=1' logs/gap-$tag.out) ok"
}
one a2 5 -rank32 dummy
one b2 5 -rank32-real auto
./ctl.sh stop > /dev/null 2>&1
st "queue pl40b done"
