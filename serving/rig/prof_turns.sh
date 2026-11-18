#!/usr/bin/env bash
# nsys window over steady multi-turn serving (later-turn prefills + decode), run inside okc-serve;
# server started with RIG_WRAP="nsys launch --session-new=rig -t cuda --cuda-graph-trace=node".
#   prof_turns.sh NAME LOGFILE [CONVERSATIONS] [FIRST_TOKENS] [WINDOW_S]
set -uo pipefail
NAME=$1; LOG=$2; NC=${3:-16}; FT=${4:-30000}; WIN=${5:-4}
OUT=/work/serving/rig/prof/$NAME
rm -f $OUT.nsys-rep $OUT.sqlite
python3 /work/serving/rig/agentic_load.py --conversations $NC --turns 8 --first-tokens $FT --turn-tokens 753 --max-tokens 220 --seed 4 > $OUT.load.txt 2>&1 &
LP=$!
# wait for the second turn of the last conversation: every conversation is then in later turns
for i in $(seq 1 1200); do
  n=$(grep -c "Prefill batch.*#cached-token: [0-9]\{5,\}" "$LOG")
  if [ "$n" -ge 3 ]; then break; fi
  sleep 0.25
done
sleep 2
nsys start --session=rig -o $OUT --sample=none --cpuctxsw=none >/dev/null 2>&1 || nsys start --session=rig -o $OUT
sleep $WIN
nsys stop --session=rig 2>&1 | tail -1
wait $LP
tail -3 $OUT.load.txt
