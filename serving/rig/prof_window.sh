#!/usr/bin/env bash
# Capture an nsys window while N requests decode (run inside okc-serve; the server must
# have been started with RIG_WRAP="nsys launch --session-new=rig -t cuda --cuda-graph-trace=node").
#   prof_window.sh N NAME [MAX_TOKENS] [WARMUP_S] [WINDOW_S]
set -uo pipefail
N=$1; NAME=$2; MT=${3:-2000}; WARM=${4:-1.5}; WIN=${5:-2}
OUT=/work/serving/rig/prof/$NAME
rm -f $OUT.nsys-rep $OUT.sqlite
python3 /work/serving/rig/hold_load.py $N --max-tokens $MT > $OUT.load.txt 2>&1 &
LP=$!
sleep $WARM
nsys start --session=rig -o $OUT --sample=none --cpuctxsw=none >/dev/null 2>&1 || nsys start --session=rig -o $OUT
sleep $WIN
nsys stop --session=rig 2>&1 | tail -1
wait $LP
cat $OUT.load.txt
ls -la $OUT.nsys-rep 2>&1 | awk '{print $5, $9}'
