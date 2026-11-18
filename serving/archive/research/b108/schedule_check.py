"""Exhaustive host-level check of the real Pipeline turn-taking (no GPU, one rank).

For every structure (parts, layers, exchanges per layer, exchanges at the part's end) the real Pipeline runs
bodies that call keep_order(L) at each layer start and hand_over() at each exchange; attention of layer L is
issued after the layer's first exchange returns (the qkv gather), as in the model. Checks:
  * every part finishes (no deadlock, no livelock: a step budget);
  * for every layer L, part p issues its attention after every q < p issued theirs (keys written first);
  * the (part, exchange) order is identical across runs with random host delays (determinism).
"""
import os, random, sys, threading, time, types, json
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
os.environ["CUDA_VISIBLE_DEVICES"] = ""
import simtorch as st
sys.modules["torch"] = st
import harness
pipe = harness._load_module("sglang.srt.layers.layernorm_sp_pipeline", harness.PIPE_PATH)

rng = random.Random(0)

class JitterSemaphore:
    def __init__(self, v=1):
        self.s = threading.Semaphore(v)
    def acquire(self, *a, **k):
        if JITTER and rng.random() < 0.3: time.sleep(rng.random() * 1e-4)
        return self.s.acquire(*a, **k)
    def release(self, n=1):
        self.s.release(n)
        if JITTER and rng.random() < 0.3: time.sleep(rng.random() * 1e-4)

JITTER = False
pipe.threading = types.SimpleNamespace(Semaphore=JitterSemaphore, Thread=threading.Thread)


def run(parts, layers, ex_per_layer, end_ex):
    log = []
    p = pipe.Pipeline(exchange_streams=[st.Stream() for _ in range(parts)], save_state=lambda: None,
                      restore_state=lambda s: None)
    budget = [0]

    def body(part):
        for L in range(layers):
            p.keep_order(L)
            for e in range(ex_per_layer):
                log.append(("ex", part, L, e))
                p.hand_over()
                budget[0] += 1
                if budget[0] > 10_000_000:
                    raise RuntimeError("livelock")
                if e == 0:
                    log.append(("attn", part, L))
        for e in range(end_ex):
            log.append(("end", part, e))
            p.hand_over()

    done = threading.Event()
    res = {}

    def go():
        try:
            p.run([lambda part=part: body(part) for part in range(parts)])
            res["ok"] = True
        except BaseException as e:
            res["exc"] = repr(e)
        done.set()

    t = threading.Thread(target=go, daemon=True)
    t.start()
    if not done.wait(30):
        return None, "HANG"
    if "exc" in res:
        return None, res["exc"]
    # KV order
    seen = {}
    for i, ev in enumerate(log):
        if ev[0] == "attn":
            seen[(ev[1], ev[2])] = i
    for L in range(layers):
        for q in range(parts):
            for pp in range(q + 1, parts):
                if seen[(pp, L)] < seen[(q, L)]:
                    return log, f"KV-ORDER part {pp} before part {q} at layer {L}"
    return log, "ok"


bad, n = [], 0
for parts in range(1, 9):
    for layers in list(range(0, 13)) + [62]:
        for ex in range(1, 7):
            for end_ex in range(0, 3):
                JITTER = False
                log1, r1 = run(parts, layers, ex, end_ex)
                n += 1
                if r1 != "ok":
                    bad.append((parts, layers, ex, end_ex, r1))
                    continue
                if parts <= 3 and layers in (0, 1, 6, 12):
                    JITTER = True
                    log2, r2 = run(parts, layers, ex, end_ex)
                    if r2 != "ok" or log2 != log1:
                        bad.append((parts, layers, ex, end_ex, "nondeterministic" if r2 == "ok" else r2))
print(json.dumps(dict(structures=n, failures=bad[:20], n_fail=len(bad))))
# The 3-part turn order of the tonight structure, first 2 layers (5 exchanges a layer).
log, _ = run(3, 2, 5, 2)
print(" ".join(f"{e[0][0]}{e[1]}.{e[2]}" + (f".{e[3]}" if len(e) > 3 else "") for e in log if e[0] != "attn")[:900])
