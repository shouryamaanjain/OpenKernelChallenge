"""Batch 86: research/b36/sched_sim_cal.py + CHUNK as a parameter and a cost line for pipelined passes (PIPE_MIN, SP0P, SP1P).
Batch 36: calibrated copy of rig/analysis/sched_sim.py (the rig file is not edited). CPU only.

A discrete-event model of one judge rung at U users: closed loop, one forward at a time, prefill first (FCFS,
<= 16,384 rows per batch, a long prompt continues as chunks and the waiting requests ride in a chunk's remainder),
otherwise one DFlash decode step for every running request. Changes from the rig model, each because the judge
data or the code says so:
- outputs: each request returns exactly the tokens it asks for, and the judge's shape gives only their mean (220,
  `output: None`): OUT_SD is their spread (0 = all 220); new rows per later turn vary (N(753, 250), >= 64);
- the min-free-slots gate as in scheduler.py: a fresh prefill waits while running > 0 and 32 - running < N
  (skipped while a long prompt is mid-chunk); default N = 4 for DFlash at --max-running-requests 32;
- overlap scheduling: a request that finishes in forward i is still counted as running (and rides in the batch)
  when forward i+1 is scheduled, and leaves after it;
- the next turn is sent GAP s after the last token (client side, outside TTFT) and reaches the waiting queue TOK s
  after that (tokenization and admission, inside TTFT);
- forward costs (ms): attention is explicit, ATT ms per row per 1,000 tokens of context (full-attention layers;
  sliding layers are in the per-row terms), because later-turn rows attend to 74-86K tokens and a first-turn
  chunk's rows to 0-74K:
    prefill of R rows, R >= SP_MIN:  SP0 + SP1 * R + ATT * sum(context) / 1000     (sequence-parallel)
    prefill of R rows, R <  SP_MIN:  SM0 + SM1 * R + ATT * sum(context) / 1000     (replicated)
    decode step of B requests:       DEC0 + DEC1 * B
- outputs: wall, tok/s/GPU (all prompt tokens incl. cached + outputs, / 8 GPUs, which is how 178 s and 147 s
  follow from the judge's 23,424 and 28,448), TTFT p90 first / later / all turns, decode p50 per request,
  e2e p50 per request, and two candidates for the judge's e2e mean (per user: outputs / sum of request latencies,
  and outputs / span), plus the time budget: first wave, later-turn prefill (batches, rows, SP or not), decode
  (steps, mean batch, ms per step), idle.
"""
import math
import random
import statistics

FIRST, NEW, OUT, TURNS = 74160, 753, 220, 13
CHUNK = 16384
GPUS = 8
MAX_RUNNING = 32
TOKENS_PER_CONV = sum(FIRST + k * (NEW + OUT) for k in range(TURNS)) + TURNS * OUT  # 1,042,834

BASE = dict(OUT_SD=0.0, SP0=70.0, SP1=0.040, SM0=22.0, SM1=0.122, ATT=0.000165, DEC0=11.4, DEC1=0.86, ACC=4.1, GAP=0.3,
            TOK=0.15, SP_MIN=4096, SLOTS=4, LAG=1)


class Req:
    __slots__ = ("slot", "turn", "send", "arrive", "rows", "left", "ctx0", "out", "remaining", "t_first", "t_last",
                 "prompt", "done_fwd")

    def __init__(self, slot, turn, send, arrive, rows, ctx0, prompt, out):
        self.slot, self.turn, self.send, self.arrive = slot, turn, send, arrive
        self.rows = self.left = rows
        self.ctx0 = ctx0  # tokens already in the KV cache when this turn's prefill starts
        self.out = self.remaining = out
        self.t_first = self.t_last = None
        self.prompt = prompt
        self.done_fwd = None


def _accept_weights(mean):
    lo, hi = 0.01, 0.999
    for _ in range(60):
        mid = (lo + hi) / 2
        w = [mid**k for k in range(8)]
        m = sum((k + 1) * w[k] for k in range(8)) / sum(w)
        lo, hi = (mid, hi) if m < mean else (lo, mid)
    q = (lo + hi) / 2
    return [q**k for k in range(8)]


def pct(v, q):
    """Linear-interpolated percentile (numpy's default)."""
    v = sorted(v)
    if not v:
        return float("nan")
    x = (len(v) - 1) * q
    i = int(math.floor(x))
    j = min(i + 1, len(v) - 1)
    return v[i] + (v[j] - v[i]) * (x - i)


def simulate(users, p, seed=0, convs_per_slot=1):
    rng = random.Random(seed)
    accw = _accept_weights(p["ACC"])
    toks = list(range(1, 9))
    t = 0.0
    pending = []  # requests sent but not yet in the waiting queue: (arrive, seq, req)
    seq = 0
    waiting, running = [], []
    ctx = {}
    conv_done = {s: 0 for s in range(users)}
    fwd = 0  # forward counter, for the overlap lag
    reqs_all = []
    budget = {"first_wave": 0.0, "later_sp": 0.0, "later_small": 0.0, "decode": 0.0, "idle": 0.0}
    nb = {"later_sp": 0, "later_small": 0, "first_chunks": 0}
    rows_b = {"later_sp": 0, "later_small": 0}
    reqs_b = {"later_sp": 0, "later_small": 0}
    dec_steps, dec_bs = 0, 0
    cd_steps = 0
    tokens_total = 0

    def send(slot, turn, when):
        nonlocal seq
        if turn == 1:
            rows, ctx0 = FIRST, 0
            ctx[slot] = FIRST
        else:
            rows = max(64, int(rng.gauss(NEW, 250)))
            ctx0 = ctx[slot]
            ctx[slot] += rows
        out = OUT if p["OUT_SD"] <= 0 else max(16, int(rng.gauss(OUT, p["OUT_SD"])))
        r = Req(slot, turn, when, when + p["TOK"], rows, ctx0, ctx[slot], out)
        ctx[slot] += out
        pending.append(r)
        reqs_all.append(r)
        seq += 1

    for s in range(users):
        send(s, 1, 0.0)
    total = users * convs_per_slot * TURNS
    finished = 0
    slots_n = int(p["SLOTS"])
    lag = int(p["LAG"])
    pdi_rem = 0

    def retire(now_fwd):
        """Requests whose last token came out of a forward at least `lag` forwards ago leave the batch."""
        nonlocal finished, tokens_total
        for r in [r for r in running if r.done_fwd is not None and now_fwd - r.done_fwd >= lag]:
            running.remove(r)
            finished += 1
            tokens_total += r.prompt + r.out
            if r.turn < TURNS:
                send(r.slot, r.turn + 1, r.t_last + p["GAP"])
            else:
                conv_done[r.slot] += 1
                if conv_done[r.slot] < convs_per_slot:
                    send(r.slot, 1, r.t_last + p["GAP"])

    while finished < total:
        retire(fwd)
        if finished >= total:
            break
        pending.sort(key=lambda r: r.arrive)
        while pending and pending[0].arrive <= t:
            waiting.append(pending.pop(0))
        if p.get("PRIO_LATER"):
            # Later turns (a long cached prefix, few new rows) go ahead of first turns that have not started; a
            # request in the middle of its chunks stays at the head.
            head = waiting[:1] if waiting and waiting[0].left < waiting[0].rows else []
            rest = waiting[len(head):]
            rest.sort(key=lambda r: (r.turn == 1, r.arrive))
            waiting[:] = head + rest
        live = [r for r in running if r.done_fwd is None]
        run_prefill = bool(waiting)
        mid_chunk = bool(waiting) and waiting[0].left < waiting[0].rows
        # Stock --prefill-decode-interval N (PDI) with --prefill-decode-interval-min-bs (PDI_MIN_BS): after a prefill
        # batch the next N scheduler rounds run no prefill while the running batch has at least PDI_MIN_BS requests.
        if pdi_rem > 0:
            if len(running) < int(p.get("PDI_MIN_BS", 1)):
                pdi_rem = 0
            else:
                pdi_rem -= 1
                run_prefill = False
        if run_prefill and not mid_chunk and running and MAX_RUNNING - len(running) < slots_n:
            run_prefill = False
        if run_prefill:
            room = MAX_RUNNING - len(running)
            chunk = int(p.get('CHUNK', CHUNK))
            left, batch = chunk, []
            for r in waiting:
                if left == 0 or (len(batch) >= room and r.left == r.rows):
                    break
                take = min(r.left, left)
                batch.append((r, take))
                left -= take
            rows = chunk - left
            att = 0.0
            for r, take in batch:
                c0 = r.ctx0 + (r.rows - r.left)
                att += take * c0 + take * (take - 1) / 2
            if rows >= p.get("PIPE_MIN", 1e18):
                # a pipelined pass: exchanges in flight behind the other parts' compute
                ms = p["SP0P"] + p["SP1P"] * rows + p["ATT"] * att / 1000
            elif rows >= p["SP_MIN"]:
                ms = p["SP0"] + p["SP1"] * rows + p["ATT"] * att / 1000
            else:
                ms = p["SM0"] + p["SM1"] * rows + p["ATT"] * att / 1000
            dt = ms / 1000
            # CD: decode steps of the requests already running are issued WHILE a pipelined pass runs (their own
            # stream): one every max(CD_GAP_MS, CD_SLOW_DEC x the step's solo time); the pass takes CD_SLOW_PRE longer
            # while any are issued. Requests that finish send their next turn; it waits for the pass to end.
            if p.get("CD") and rows >= p.get("PIPE_MIN", 1e18) and any(r.done_fwd is None for r in running):
                end = t + dt * (1 + p["CD_SLOW_PRE"])
                tt = t
                while True:
                    live_n = [r for r in running if r.done_fwd is None]
                    if not live_n:
                        break
                    step = max(p["CD_GAP_MS"], p["CD_SLOW_DEC"] * (p["DEC0"] + p["DEC1"] * len(running))) / 1000
                    if tt + step > end:
                        break
                    tt += step
                    dec_steps += 1
                    dec_bs += len(live_n)
                    cd_steps += 1
                    fwd += 1
                    for r in live_n:
                        r.remaining -= rng.choices(toks, weights=accw)[0]
                        if r.remaining <= 0:
                            r.t_last = tt
                            r.done_fwd = fwd
                    retire(fwd)
                dt = end - t
            first_rows = any(r.turn == 1 for r, _ in batch)
            if first_rows:
                budget["first_wave"] += dt
                nb["first_chunks"] += 1
            else:
                k = "later_sp" if rows >= p["SP_MIN"] else "later_small"
                budget[k] += dt
                nb[k] += 1
                rows_b[k] += rows
                reqs_b[k] += len(batch)
            t += dt
            fwd += 1
            pdi_rem = int(p.get("PDI", 0))
            for r, take in batch:
                r.left -= take
                if r.left == 0:
                    waiting.remove(r)
                    r.t_first = t
                    r.remaining = r.out - 1
                    running.append(r)
        elif live:
            dt = (p["DEC0"] + p["DEC1"] * len(running)) / 1000
            budget["decode"] += dt
            dec_steps += 1
            dec_bs += len(live)
            t += dt
            fwd += 1
            for r in live:
                r.remaining -= rng.choices(toks, weights=accw)[0]
                if r.remaining <= 0:
                    r.t_last = t
                    r.done_fwd = fwd
        elif running:
            fwd += 1  # nothing live: the scheduler processes the finished ones
        else:
            nxt = min(r.arrive for r in pending)
            budget["idle"] += nxt - t
            t = nxt

    first = [r.t_first - r.send for r in reqs_all if r.turn == 1]
    later = [r.t_first - r.send for r in reqs_all if r.turn > 1]
    lat = {}
    span = {}
    outs = {}
    for r in reqs_all:
        outs[r.slot] = outs.get(r.slot, 0) + r.out
        lat[r.slot] = lat.get(r.slot, 0.0) + (r.t_last - r.send)
        span[r.slot] = max(span.get(r.slot, 0.0), r.t_last)
    return dict(
        wall=t,
        tput=tokens_total / t / GPUS,
        ttft_first=pct(first, 0.9),
        ttft_later=pct(later, 0.9),
        ttft_later_p50=pct(later, 0.5),
        ttft_all=pct(first + later, 0.9),
        dec_p50=statistics.median((r.out - 1) / (r.t_last - r.t_first) for r in reqs_all if r.t_last > r.t_first),
        e2e_p50=statistics.median(r.out / (r.t_last - r.send) for r in reqs_all),
        e2e_lat=statistics.mean(outs[k] / v for k, v in lat.items()),
        e2e_span=statistics.mean(outs[k] / v for k, v in span.items()),
        budget=budget,
        nb=nb,
        rows_b=rows_b,
        reqs_b=reqs_b,
        dec_steps=dec_steps,
        cd_steps=cd_steps,
        dec_mean_bs=dec_bs / max(dec_steps, 1),
    )


def run(users, p, seeds=(0, 1, 2, 3), convs_per_slot=None):
    if convs_per_slot is None:
        convs_per_slot = 1 if users == 32 else 2
    rs = [simulate(users, p, seed=s, convs_per_slot=convs_per_slot) for s in seeds]
    keys = [k for k, v in rs[0].items() if isinstance(v, float)] + ["dec_steps", "cd_steps"]
    out = {k: sum(r[k] for r in rs) / len(rs) for k in keys}
    for k in ("budget", "nb", "rows_b", "reqs_b"):
        out[k] = {kk: sum(r[k][kk] for r in rs) / len(rs) for kk in rs[0][k]}
    out["dec_mean_bs"] = sum(r["dec_mean_bs"] for r in rs) / len(rs)
    return out


def describe(o):
    b, nb, rb, qb = o["budget"], o["nb"], o["rows_b"], o["reqs_b"]
    lines = [
        f"wall {o['wall']:.1f} s, tok/s/GPU {o['tput']:.0f}; TTFT p90 first {o['ttft_first']:.1f} s, later "
        f"{o['ttft_later']:.3f} s (p50 {o['ttft_later_p50']:.3f}), all {o['ttft_all']:.3f} s; decode p50 "
        f"{o['dec_p50']:.1f}; e2e p50 {o['e2e_p50']:.1f}, e2e mean {o['e2e_lat']:.1f} (latency sum) / "
        f"{o['e2e_span']:.1f} (span)",
        f"  first wave {b['first_wave']:.1f} s in {nb['first_chunks']:.0f} chunks; later-turn prefill: SP "
        f"{b['later_sp']:.1f} s in {nb['later_sp']:.1f} batches of {rb['later_sp'] / max(nb['later_sp'], 1):.0f} rows "
        f"({qb['later_sp'] / max(nb['later_sp'], 1):.1f} requests), replicated {b['later_small']:.1f} s in "
        f"{nb['later_small']:.1f} batches of {rb['later_small'] / max(nb['later_small'], 1):.0f} rows "
        f"({qb['later_small'] / max(nb['later_small'], 1):.1f} requests); decode {b['decode']:.1f} s in "
        f"{o['dec_steps']:.0f} steps, mean batch {o['dec_mean_bs']:.1f}, "
        f"{1000 * b['decode'] / max(o['dec_steps'], 1):.1f} ms per step; idle {b['idle']:.1f} s",
    ]
    return "\n".join(lines)
