#!/usr/bin/env bash
# run_interval_ab.sh NAME "extra flags"  -> TP1 one-rank-shaped rig, 32 multi-turn users, prints throughput,
# TTFT and how many requests each prefill batch held. Env: CONVS (32) TURNS (6) FIRST (6000) TREE
NAME=$1; EXTRA=${2:-}
cd /home/ubuntu/okc-work/serving/rig
./ctl.sh stop >/dev/null 2>&1
MODEL_SUFFIX=-rank32 CHUNKED_PREFILL=16384 LOG=/work/serving/rig/logs/ab-$NAME.log \
  ./launch.sh 1 5 ${TREE:-/work/serving/wt-sp} $EXTRA > /tmp/ab-$NAME-launch.out 2>&1 &
sleep 30
./ctl.sh wait 30000 1500 || { tail -30 logs/ab-$NAME.log | cut -c1-300; exit 1; }
docker exec okc-serve python3 /work/serving/rig/agentic_load.py --conversations ${CONVS:-32} --turns ${TURNS:-6} \
  --first-tokens ${FIRST:-6000} --first-messages 9 --turn-tokens 753 --max-tokens 120-320 --seed 3 \
  --json /work/serving/rig/logs/ab-$NAME.json > logs/ab-$NAME.load.txt 2>&1
sed -n '/=== summary ===/,$p' logs/ab-$NAME.load.txt
python3 - "$NAME" <<'PY'
import re, sys
n = sys.argv[1]
seqs = [int(m.group(1)) for m in re.finditer(r"Prefill batch, #new-seq: (\d+), #new-token: (\d+)", open(f"logs/ab-{n}.log").read())]
toks = [int(m.group(2)) for m in re.finditer(r"Prefill batch, #new-seq: (\d+), #new-token: (\d+)", open(f"logs/ab-{n}.log").read())]
small = [(s, t) for s, t in zip(seqs, toks) if t < 5000 * max(s, 1) and t > 200]
print(f"prefill batches: {len(seqs)}  later-turn-sized: {len(small)}  mean reqs/batch {sum(s for s, _ in small) / max(len(small), 1):.2f}  max {max((s for s, _ in small), default=0)}")
PY
./ctl.sh stop
