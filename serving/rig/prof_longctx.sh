#!/usr/bin/env bash
# nsys window over decode steps with long contexts (run inside okc-serve; server started with
# RIG_WRAP="nsys launch --session-new=rig -t cuda --cuda-graph-trace=node" and LOG set).
#   prof_longctx.sh NAME LOGFILE [CONVERSATIONS] [FIRST_TOKENS] [WINDOW_S]
# Starts N conversations with a long first turn and many output tokens, waits until the server log
# shows all N decoding together, then captures WINDOW_S seconds.
set -uo pipefail
NAME=$1; LOG=$2; NC=${3:-16}; FT=${4:-74000}; WIN=${5:-2}
OUT=/work/serving/rig/prof/$NAME
rm -f $OUT.nsys-rep $OUT.sqlite
python3 /work/serving/rig/agentic_load.py --conversations $NC --turns 1 --first-tokens $FT --max-tokens 3000 --seed 3 > $OUT.load.txt 2>&1 &
LP=$!
for i in $(seq 1 600); do
  if tail -3 "$LOG" | grep -q "Decode batch, #running-req: $NC,"; then break; fi
  sleep 0.5
done
sleep 1
nsys start --session=rig -o $OUT --sample=none --cpuctxsw=none >/dev/null 2>&1 || nsys start --session=rig -o $OUT
sleep $WIN
nsys stop --session=rig 2>&1 | tail -1
tail -2 "$LOG" | cut -c1-220
kill $LP 2>/dev/null
ls -la $OUT.nsys-rep 2>&1 | awk '{print $5, $9}'
