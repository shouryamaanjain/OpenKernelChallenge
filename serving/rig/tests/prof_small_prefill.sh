#!/usr/bin/env bash
# Kernel timeline of one later-turn prefill on the one-rank rig model (rank32, TP1, graphs on):
# a 74K-token prompt is prefilled first, then nsys records the request that extends it by NEW tokens.
#   prof_small_prefill.sh TREE NAME [NEW=800] [CTX=74000]     -> rig/prof/NAME.sqlite, rig/prof/NAME.txt
set -uo pipefail
TREE=$1; NAME=$2; NEW=${3:-800}; CTX=${4:-74000}
RIG=/home/ubuntu/okc-work/serving/rig
cd $RIG
./ctl.sh stop > /dev/null 2>&1
RIG_WRAP="nsys launch --session-new=rig -t cuda --cuda-graph-trace=node" MODEL_SUFFIX=-rank32 CHUNKED_PREFILL=16384 \
  LOG=/work/serving/rig/logs/prof-$NAME.log nohup ./launch.sh 1 5 $TREE > /tmp/prof-$NAME-launch.out 2>&1 &
sleep 40
./ctl.sh wait 30000 1500 || { tail -5 logs/prof-$NAME.log; exit 1; }
docker exec -i okc-serve python3 - "$NEW" "$CTX" "$NAME" <<'PY'
import json, random, subprocess, sys, time, urllib.request
new, ctx, name = int(sys.argv[1]), int(sys.argv[2]), sys.argv[3]
rng = random.Random(11)
ids = [rng.randrange(1000, 150000) for _ in range(ctx + 12 * new)]
def post(n, max_new):
    body = {"input_ids": ids[:n], "sampling_params": {"max_new_tokens": max_new, "temperature": 0, "ignore_eos": True}}
    req = urllib.request.Request("http://127.0.0.1:30000/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=1800) as r:
        out = json.loads(r.read())
    return time.perf_counter() - t0, out["meta_info"]
print("first turn:", post(ctx, 1))
print("warm later turn:", post(ctx + new, 1))          # same shapes once, outside the trace
subprocess.run(["nsys", "start", "--session=rig", "-o", f"/work/serving/rig/prof/{name}", "--force-overwrite=true", "--sample=none", "--cpuctxsw=none"], check=True)
for k in range(2, 10):  # eight later turns; short windows lose the CUDA trace buffers
    dt, meta = post(ctx + k * new, 1)
    print(f"traced later turn: {dt * 1e3:.1f} ms, prompt {meta['prompt_tokens']} cached {meta.get('cached_tokens')}")
    time.sleep(0.3)
time.sleep(1.5)
subprocess.run(["nsys", "stop", "--session=rig"], check=True)
PY
./ctl.sh stop > /dev/null 2>&1
docker exec okc-serve bash -c "cd /work/serving/rig/prof && rm -f $NAME.sqlite && nsys export --type=sqlite -o $NAME.sqlite $NAME.nsys-rep > /dev/null 2>&1; ls -la $NAME.sqlite | cut -c20-80"
