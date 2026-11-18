#!/usr/bin/env bash
# Prefill time of a 74K-token prompt against --chunked-prefill-size, chunks above the prefill graph ceiling
# (eager), on the 20-layer one-rank rig model.   chunk_size_ab.sh TREE "8192 16384 32768" [PGM=2048]
# Prints the warm TTFT (third of three distinct 74K prompts) per chunk size. No SP at TP1: this only shows the
# per-chunk fixed cost of eager forwards, not the collectives.
set -uo pipefail
TREE=$1; SIZES=$2; PGM=${3:-2048}
RIG=/home/ubuntu/okc-work/serving/rig
cd $RIG
for cs in $SIZES; do
  ./ctl.sh stop > /dev/null 2>&1
  MODEL_SUFFIX=-rank32 CHUNKED_PREFILL=$cs PREFILL_GRAPH_MAX=$PGM LOG=/work/serving/rig/logs/chunk-ab-$cs.log \
    nohup ./launch.sh 1 20 $TREE --max-prefill-tokens $cs > /dev/null 2>&1 &
  sleep 40
  ./ctl.sh wait 30000 1500 > /dev/null || { echo "chunk $cs: launch failed"; tail -3 logs/chunk-ab-$cs.log | cut -c1-300; continue; }
  docker exec -i okc-serve python3 - $cs <<'PY'
import json, random, sys, time, urllib.request
cs = sys.argv[1]
def post(ids):
    body = {"input_ids": ids, "sampling_params": {"max_new_tokens": 1, "temperature": 0, "ignore_eos": True}}
    req = urllib.request.Request("http://127.0.0.1:30000/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as r:
        json.loads(r.read())
    return time.perf_counter() - t0
ts = []
for k in range(4):
    rng = random.Random(50 + k)
    ts.append(post([rng.randrange(1000, 150000) for _ in range(74160)]))
print(f"chunk {cs}: 74,160-token prefills {', '.join(f'{t:.3f}' for t in ts)} s; warm mean {sum(ts[1:]) / 3:.3f} s")
PY
  echo "   used after: $(nvidia-smi --query-gpu=memory.used --format=csv,noheader)"
done
./ctl.sh stop > /dev/null 2>&1
