#!/usr/bin/env bash
# Is the SP communicator created at load or inside the first large prefill? (from research/b57/warmup.md)
#   warmup_check.sh NAME...   (default: V3 V4; V4 calls layernorm_sp.warm_up_collectives() at load)
# Per tree: NCCL "Init COMPLETE" lines before the server is ready, and after the first >= 4,096-row prefill; plus
# the wall time of the first and second 6,000-token prompt (the first pays whatever is created lazily).
cd /home/ubuntu/okc-work/serving/rig
for T in ${@:-V3 V4}; do
  ./ctl.sh stop > /dev/null 2>&1
  rm -f logs/warm-$T.log
  MODEL_SUFFIX=-e128h64 CHUNKED_PREFILL=8192 PREFILL_GRAPH_MAX=2048 MAX_TOTAL_TOKENS=200000 \
    EXTRA_ENV="NCCL_DEBUG=INFO NCCL_DEBUG_SUBSYS=INIT" LOG=/work/serving/rig/logs/warm-$T.log \
    nohup ./launch.sh 4 5 /work/serving/snap-$T --enable-layernorm-sp --layernorm-sp-min-tokens 1024 > /dev/null 2>&1 &
  sleep 40; ./ctl.sh wait 30000 1500 || { echo "$T launch failed"; continue; }
  for i in 1 2; do
    t0=$(date +%s.%N)
    docker exec okc-serve python3 /work/serving/rig/tests/sp_compare.py record /work/serving/rig/logs/warm-$T-$i.json \
      --lengths 6000 --new 8 > /dev/null 2>&1
    echo "$T prompt $i: $(python3 -c "import time,sys; print(f'{time.time() - float(sys.argv[1]):.2f} s')" $t0)"
  done
  ./ctl.sh stop > /dev/null 2>&1
  python3 - logs/warm-$T.log <<'PY'
import re, sys
lines = open(sys.argv[1], errors="replace").read().splitlines()
ready = next((i for i, l in enumerate(lines) if "fired up" in l), len(lines))
first_sp = next((i for i, l in enumerate(lines) if (m := re.search(r"Prefill batch.*#new-token: (\d+)", l)) and int(m.group(1)) >= 4096), len(lines))
inits = [i for i, l in enumerate(lines) if "Init COMPLETE" in l]
print(sys.argv[1], "| Init COMPLETE before ready:", sum(i < ready for i in inits),
      "| between ready and the first SP prefill line:", sum(ready < i < first_sp for i in inits),
      "| after the first SP prefill line:", sum(i > first_sp for i in inits))
PY
done
echo "WARMUP CHECK done $(date -u +%T)"
