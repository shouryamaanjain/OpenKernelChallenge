#!/usr/bin/env bash
# Capture an nsys window over one long first-turn prefill (run inside okc-serve; the server must
# have been started with RIG_WRAP="nsys launch --session-new=rig -t cuda --cuda-graph-trace=node").
#   prof_prefill.sh NAME [FIRST_TOKENS] [CONVERSATIONS] [TURNS] [MAX_TOKENS]
set -uo pipefail
NAME=$1; FT=${2:-74000}; NC=${3:-1}; TURNS=${4:-1}; MT=${5:-8}
OUT=/work/serving/rig/prof/$NAME
mkdir -p /work/serving/rig/prof
rm -f $OUT.nsys-rep $OUT.sqlite
nsys start --session=rig -o $OUT --sample=none --cpuctxsw=none >/dev/null 2>&1 || nsys start --session=rig -o $OUT
python3 /work/serving/rig/agentic_load.py --conversations $NC --turns $TURNS --first-tokens $FT --turn-tokens 753 --max-tokens $MT --seed 7 > $OUT.load.txt 2>&1
nsys stop --session=rig 2>&1 | tail -1
tail -4 $OUT.load.txt
ls -la $OUT.nsys-rep 2>&1 | awk '{print $5, $9}'
