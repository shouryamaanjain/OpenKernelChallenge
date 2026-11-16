"""Read the Nov 17 check of the pipelined-SP tree (and the scored V9 run when it is there).

    python3 research/b83/read_pl_check.py
Job ids from the job files of that night in rig/logs.
Prints the 32-user rung against the references, the memory reading, the gates, and the load-time lines of the
startup log (SP collectives, the pipeline exchange over CUDA IPC or its fall-back).
"""
import json
import os
import re

LOGS = "/home/ubuntu/okc-work/serving/rig/logs"
REFS = {"patch-M scored Nov 15": 28655, "patch-S2 + lending check Nov 16": 29785, "patch-U check Nov 16 (o_proj, 0.78)": 30448}


def job(name):
    for stem in ("auto-nov17b", "auto-nov17"):
        p = f"{LOGS}/{stem}.{name}.job"
        if os.path.exists(p) and os.path.getsize(p):
            return open(p).read().strip()
    return None


def load(jid):
    try:
        return json.load(open(f"{LOGS}/judge-{jid[:8]}.json"))
    except (OSError, ValueError, TypeError):
        return {}


def rung(d, users):
    for g in (d.get("result") or {}).get("rungs", []):
        if g.get("concurrency") == users:
            return g
    return {}


v9 = load(job("scored"))
c32_v9 = rung(v9, 32).get("tok_s_per_gpu")
for name in ("check1", "check2", "check3", "scored"):
    jid = job(name)
    d = load(jid)
    r = d.get("result") or {}
    print(f"{name}: job {jid} status {d.get('status')} passed {r.get('passed')} memory over stock {(r.get('gpu_memory') or {}).get('over_stock_gb')} "
          f"startup_s {r.get('startup_s')} score {(r.get('frontier') or {}).get('score')}")
    for g in r.get("rungs", []):
        print(f"   c{g['concurrency']}: {g['tok_s_per_gpu']:.0f} tok/s/GPU, {g['tok_s_per_user_e2e']} tok/s/user, TTFT first p90 {g['ttft_first_p90_s']} later {g['ttft_later_p90_s']}, "
              f"acceptance {g.get('acceptance')}, cache hit {g.get('cache_hit')}")
    c = r.get("correctness") or {}
    lt = r.get("later_turns") or {}
    if c or lt:
        print(f"   gates: prefill KL {c.get('prefill_kl_mean')} decode KL {c.get('decode_kl_mean')} agreement {lt.get('first_agreement')} / {lt.get('later_agreement')} "
              f"reasons {c.get('reasons')} {lt.get('reasons')}")


def wave(g):
    """First wave of the 32-user rung from its first-turn TTFT p90 (0.903 of the wave by the calibrated scheduler
    model), and the time per layer per 16,384 rows that it implies (32 prompts of 74,160 tokens, 62 layers)."""
    t = g.get("ttft_first_p90_s")
    if not t:
        return "no first-turn TTFT"
    w = t / 0.903
    return f"first wave ~{w:.1f} s, {w / (32 * 74160 / 16384) / 62 * 1e3:.2f} ms per layer per 16,384 rows"


for name in ("scored", "check3"):
    g = rung(load(job(name)), 32)
    if g:
        print(f"{name} at 32 users: {wave(g)}")
pl = rung(load(job("check3")), 32).get("tok_s_per_gpu")
if pl:
    print(f"\npipelined tree at 32 users: {pl:.0f} tok/s/GPU")
    if c32_v9:
        print(f"   vs patch-V9's scored 32-user rung tonight {c32_v9:.0f}: x{pl / c32_v9:.3f}")
    for k, v in REFS.items():
        print(f"   vs {k} {v}: x{pl / v:.3f}")
jid = job("check3")
if jid:
    try:
        log = open(f"{LOGS}/judge-{jid[:8]}.startup.log", errors="replace").read()
    except OSError:
        log = ""
    seen = set()
    for line in log.split("\n"):
        if re.search(r"SP pipeline|SP collectives of|Traceback|Error|unusable|pipelin", line):
            key = re.sub(r"^\[[^\]]*\]\s*", "", line)[:200]
            if key not in seen:
                seen.add(key)
                print("   log:", line[:260])
    print(f"   startup log: {len(log)} bytes")
