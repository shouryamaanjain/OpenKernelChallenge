"""Read the Nov 18 judge runs: checks 1 / 2 / 3 (patch-PL9p at 4, 16 and 32 users; plan of Nov 17 13:00 UTC) and
the scored run (job ids from the job files of that night in rig/logs).

    python3 research/b87/read_nov18.py
Per run: rungs with the ratio to stock on the same node, memory against stock, gates, the first wave per layer,
and the load-time lines (SP collectives, the CUDA IPC exchange with its host share and the host time of a kernel
launch). Then PL9p against PL5p at 32 users and the host cost of a part's layer on the judge.
"""
import json
import os
import re

LOGS = "/home/ubuntu/okc-work/serving/rig/logs"
REFS = {"PL5 check Nov 17 (32 users)": 33016, "PL5 scored rung Nov 17 (32 users)": 33122, "PL5 scored rung Nov 17 (16 users)": 28046,
        "PL5 scored rung Nov 17 (4 users)": 20203, "PL5 scored rung Nov 17 (1 users)": 11489, "V9 check Nov 17 (4 users)": 18768,
        "V9 check Nov 17 (16 users)": 26600}


PREFIX = os.environ.get("PREFIX", "auto-nov18")  # PREFIX=auto-nov17b reads the Nov 17 files (a self-test)


def job(name):
    for p in (f"{LOGS}/{PREFIX}.{name}.job", f"{LOGS}/fallback-nov18.{name}.job"):
        if os.path.exists(p) and os.path.getsize(p):
            return open(p).read().strip()
    return None


def load(jid):
    try:
        return json.load(open(f"{LOGS}/judge-{jid[:8]}.json"))
    except (OSError, ValueError, TypeError):
        return {}


def args(name):
    try:
        return open(f"{LOGS}/{PREFIX}.{name}.args").read().split()[:3]
    except OSError:
        return []


def stock(r):
    """Stock's tok/s/GPU per load: a check carries it under vs_stock, a scored run in the frontier's points."""
    out = {g.get("concurrency"): (g.get("stock") or {}).get("tok_s_per_gpu") for g in (r.get("vs_stock") or {}).get("rungs", [])}
    out.update({p.get("concurrency"): p.get("stock_tok_s_per_gpu") for p in (r.get("frontier") or {}).get("points", [])})
    return out


def wave(g):
    """Time per first-turn prompt of a rung from its first-turn TTFT p90, and the time per layer per 16,384 rows it
    implies (prompts of 74,160 tokens, 62 layers). The p90 falls at 28.9 prompts of a 32-prompt wave; at 16 users a
    repetition has two conversations per slot, so p90 of its 32 first turns sits at 12.9 prompts of the 16-prompt
    wave, not 14.4 (idea round 1, Nov 17: the old 0.903 factor made the 16-user wave look 11% faster)."""
    t, c = g.get("ttft_first_p90_s"), g.get("concurrency")
    at = {32: 28.9, 16: 12.9}.get(c)
    if not t or not at:
        return ""
    per_prompt = t / at
    return f"first wave: {per_prompt:.2f} s per prompt = {per_prompt / (74160 / 16384) / 62 * 1e3:.2f} ms per layer per 16,384 rows"


tput, host = {}, {}
for name in ("check1", "check2", "check3", "scored"):
    jid = job(name)
    if not jid:
        print(f"{name}: no job yet")
        continue
    d = load(jid)
    r = d.get("result") or {}
    st = stock(r)
    print(f"{name} ({' '.join(args(name))}): job {jid} status {d.get('status')} passed {r.get('passed')} memory over stock "
          f"{(r.get('gpu_memory') or {}).get('over_stock_gb')} startup_s {r.get('startup_s')} score {(r.get('frontier') or {}).get('score')}")
    for g in r.get("rungs", []):
        c = g["concurrency"]
        ratio = f" (stock {st[c]:.0f}, x{g['tok_s_per_gpu'] / st[c]:.3f})" if st.get(c) else ""
        print(f"   c{c}: {g['tok_s_per_gpu']:.0f} tok/s/GPU{ratio}, {g['tok_s_per_user_e2e']} tok/s/user, TTFT first p90 {g['ttft_first_p90_s']} "
              f"later {g['ttft_later_p90_s']}, decode p50 {g.get('tok_s_per_user_p50')}, acceptance {g.get('acceptance')}, cache hit {g.get('cache_hit')}")
        if c >= 16:
            print(f"        {wave(g)}")
        tput[(name, c)] = g["tok_s_per_gpu"]
    c, lt = r.get("correctness") or {}, r.get("later_turns") or {}
    if c or lt:
        print(f"   gates: prefill KL {c.get('prefill_kl_mean')} decode KL {c.get('decode_kl_mean')} agreement {lt.get('first_agreement')} / "
              f"{lt.get('later_agreement')} reasons {c.get('reasons')} {lt.get('reasons')}")
    try:
        log = open(f"{LOGS}/judge-{jid[:8]}.startup.log", errors="replace").read()
    except OSError:
        log = ""
    seen = set()
    for line in log.split("\n"):
        if re.search(r"SP pipeline|SP collectives of|Traceback|Error|unusable|max_total_num_tokens|avail mem=.*KV", line):
            key = re.sub(r"^.*?\]\s*", "", line)[:160]
            if key not in seen:
                seen.add(key)
                print("   log:", line.strip()[:250])
        m = re.search(r"one byte from each in ([\d.]+) ms, ([\d.]+) of it on the host; a kernel launch ([\d.]+) ms", line)
        if m:
            host[name] = tuple(float(x) for x in m.groups())

print()
for (name, c), v in tput.items():
    for k, ref in REFS.items():
        if f"({c} users)" in k:
            print(f"   {name} c{c} {v:.0f} vs {k} {ref}: x{v / ref:.3f}")
for name, (total, share, launch) in host.items():
    # A part's layer: about 40 launches and 5.4 pulled exchanges (rig probe RIG_HOST_TIME, Nov 17).
    work = 40 * launch + 5.4 * share
    print(f"host on the judge ({name}): exchange {share:.3f} ms of {total:.3f}, launch {1e3 * launch:.1f} us -> ~{work:.2f} ms per part-layer; "
          f"four 8,192-row parts need ~{4 * work:.1f} ms of host per 32,768-row layer (GPU today ~17 ms, target 12.4-13)")
