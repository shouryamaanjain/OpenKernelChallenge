#!/usr/bin/env bash
# Kernel timeline of DFlash decode cycles on the one-rank rig model (rank32, TP1, graphs on) at long context.
#   prof_decode.sh TREE NAME [CTX=74000] [BATCH=1] [NEW=96] [extra sglang flags...]
# Prefills BATCH distinct CTX-token prompts (cached), then nsys records the BATCH concurrent requests that
# generate NEW tokens each on those cached prefixes. -> rig/prof/NAME.sqlite ; prints decode tok/s per request.
set -uo pipefail
TREE=$1; NAME=$2; CTX=${3:-74000}; BATCH=${4:-1}; NEW=${5:-96}; shift $(( $# < 5 ? $# : 5 ))
RIG=/home/ubuntu/okc-work/serving/rig
cd $RIG
./ctl.sh stop > /dev/null 2>&1
RIG_WRAP="nsys launch --session-new=rig -t cuda --cuda-graph-trace=node" MODEL_SUFFIX=-rank32 CHUNKED_PREFILL=16384 \
  LOG=/work/serving/rig/logs/prof-$NAME.log nohup ./launch.sh 1 5 $TREE "$@" > /tmp/prof-$NAME-launch.out 2>&1 &
sleep 40
./ctl.sh wait 30000 1500 || { tail -5 logs/prof-$NAME.log | cut -c1-300; exit 1; }
docker exec -i okc-serve python3 - "$CTX" "$BATCH" "$NEW" "$NAME" <<'PY'
import json, random, subprocess, sys, threading, time, urllib.request
ctx, batch, new, name = int(sys.argv[1]), int(sys.argv[2]), int(sys.argv[3]), sys.argv[4]
prompts = []
for b in range(batch):
    rng = random.Random(100 + b)
    prompts.append([rng.randrange(1000, 150000) for _ in range(ctx)])
def post(ids, max_new):
    body = {"input_ids": ids, "sampling_params": {"max_new_tokens": max_new, "temperature": 0, "ignore_eos": True}}
    req = urllib.request.Request("http://127.0.0.1:30000/generate", data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    t0 = time.perf_counter()
    with urllib.request.urlopen(req, timeout=3600) as r:
        out = json.loads(r.read())
    return time.perf_counter() - t0, out["meta_info"]
for p in prompts:
    dt, meta = post(p, 1)
print(f"prefilled {batch} x {ctx} tokens")
def run(tag):
    res = [None] * batch
    def one(i):
        res[i] = post(prompts[i], new + 1)
    ts = [threading.Thread(target=one, args=(i,)) for i in range(batch)]
    t0 = time.perf_counter()
    for t in ts: t.start()
    for t in ts: t.join()
    wall = time.perf_counter() - t0
    done = sum(m["completion_tokens"] for _, m in res)
    cached = sum(m.get("cached_tokens") or 0 for _, m in res)
    print(f"{tag}: batch {batch}, {done} tokens in {wall:.3f} s -> {done / wall / batch:.1f} tok/s per request ({1000 * wall / (done / batch):.2f} ms per token), cached {cached}")
run("warm-up")
subprocess.run(["nsys", "start", "--session=rig", "-o", f"/work/serving/rig/prof/{name}", "--force-overwrite=true", "--sample=none", "--cpuctxsw=none"], check=True)
run("traced")
run("traced")
time.sleep(1.5)
subprocess.run(["nsys", "stop", "--session=rig"], check=True)
run("untraced")
PY
./ctl.sh stop > /dev/null 2>&1
docker exec okc-serve bash -c "cd /work/serving/rig/prof && rm -f $NAME.sqlite && nsys export --type=sqlite -o $NAME.sqlite $NAME.nsys-rep > /dev/null 2>&1; ls -la $NAME.sqlite | cut -c20-80"
