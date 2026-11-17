"""Batch 95: research/b86/sched_sim_pl.py + passes cut into parts as snap-PL9q3's pipeline_cuts does (PART), the halves
rule (HALVES), an even split of a request's last two chunks (EVEN), a host cost per part-layer (H), a GPU fixed cost
per part-layer (PF), an optional exposure term for unequal or small parts (EXPO), per-request random streams (CRN)
and a first-turn length spread (FIRST_SPREAD). CPU only. With none of these keys set, every number is
sched_sim_pl.py's (research/b95/check_repro.py compares them).

New keys (all optional):
  PART        rows of a part (--layernorm-sp-pipeline-part-tokens). Set: an SP pass (rows >= SP_MIN) is cut like
              pipeline_cuts (a cut every PART rows while >= MIN_PART rows stay after it; parts of PART x
              ceil(rows / (8 PART)) past 8 parts); a pass of >= 2 parts is pipelined, PIPE_MIN is ignored.
              Unset: the original PIPE_MIN rule and cost lines.
  MIN_PART    4096 (_MIN_PART_TOKENS).   TP  8 (a half's cut is a multiple of it).
  HALVES      1: an SP pass that stays one part and has >= HALVES_MIN (default MIN_PART) rows is cut at
              ceil_align(rows // 2, TP) (PL9q3's rule).
  EVEN        1: the request at the head of a pass with CHUNK < left < 2 CHUNK takes ceil_align(ceil(left / 2), TP)
                 rows; after it only requests that fit whole may join the pass (stock tracks one chunked request).
              2: as 1, but only when the other waiting requests' rows could not fill the tail pass anyway
                 (their sum < 2 CHUNK - left).
  EVEN_SMART  1 (needs PART): only when the unsplit tail (left - CHUNK) would be one part and each even half has
              >= 2 parts (left - take >= PART + MIN_PART).
  Pipelined pass of k parts (ms); A = ATT * sum(context) / 1000 (full-attention layers), L = 62, LF = 16 of them:
    GPU   SP0P + SP1P_k * rows + PF * L * (k - rows / PF_REF) + A    SP1P_k = SP1P if k = 2 else SP1P3
    wall  SP0P + (L - LF) * max(g_s + e_s, k H) + LF * max(g_f + e_f, k H)
          g_s = (GPU - SP0P - A) / L (a sliding layer), g_f = g_s + A / LF (a full-attention layer)
          e = 0, or with EXPO=1 the exchange time no other part's compute covers:
              max(0, max_j (x_j - sum_{i != j} c_i)), c_j = g s_j / rows, x_j = X0 + XR s_j
    A one-part pass keeps the calibrated lines (SP0 + SP1 rows, or SM0 + SM1 rows below SP_MIN, + A).
  CRN           1: each request draws its new rows, output length and acceptances from its own stream, so two
                variants see the same requests (paired comparisons); the run then differs from the original's draws.
  FIRST_SPREAD  s: first-turn rows uniform in FIRST x [1 - s, 1 + s], rounded to 8 (needs CRN).

Batch 86 / 36 description (unchanged):
A discrete-event model of one judge rung at U users: closed loop, one forward at a time, prefill first (FCFS,
<= CHUNK rows per batch, a long prompt continues as chunks and the waiting requests ride in a chunk's remainder),
otherwise one DFlash decode step for every running request. Min-free-slots gate, overlap scheduling (LAG), client
GAP and TOK, forward costs with explicit attention, outputs as in sched_sim_pl.py.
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
                 "prompt", "done_fwd", "rng", "conv", "shared")

    def __init__(self, slot, turn, send, arrive, rows, ctx0, prompt, out):
        self.slot, self.turn, self.send, self.arrive = slot, turn, send, arrive
        self.rows = self.left = rows
        self.ctx0 = ctx0  # tokens already in the KV cache when this turn's prefill starts
        self.out = self.remaining = out
        self.t_first = self.t_last = None
        self.prompt = prompt
        self.done_fwd = None
        self.rng = None
        self.conv = 0
        self.shared = False  # a first turn that shared a pass with another first turn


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


def ceil_align(x, a):
    return -(-x // a) * a


def pass_parts(n, p):
    """Rows of each part of an SP pass of n rows: snap-PL9q3 pipeline_cuts (halves only with HALVES)."""
    part0 = int(p["PART"])
    minp = int(p.get("MIN_PART", 4096))
    part = part0 * -(-n // (part0 * 8))  # _part_tokens, _MAX_PARTS = 8
    cuts = [c for c in range(part, n, part) if n - c >= minp]
    if not cuts and p.get("HALVES") and n >= int(p.get("HALVES_MIN", minp)):
        cuts = [ceil_align(n // 2, int(p.get("TP", 8)))]
    b = [0, *cuts, n]
    return [b[i + 1] - b[i] for i in range(len(b) - 1)]


def pass_cost(rows, att_ms, p):
    """(ms, parts) of a prefill pass of `rows` rows whose attention costs att_ms."""
    if "PART" not in p:  # the original rule, same arithmetic
        if rows >= p.get("PIPE_MIN", 1e18):
            return p["SP0P"] + p["SP1P"] * rows + att_ms, None
        if rows >= p["SP_MIN"]:
            return p["SP0"] + p["SP1"] * rows + att_ms, [rows]
        return p["SM0"] + p["SM1"] * rows + att_ms, [rows]
    if rows < p["SP_MIN"]:
        return p["SM0"] + p["SM1"] * rows + att_ms, [rows]
    parts = pass_parts(rows, p)
    k = len(parts)
    if k == 1:
        return p["SP0"] + p["SP1"] * rows + att_ms, parts
    L, LF = int(p.get("L", 62)), int(p.get("LF", 16))
    sp1 = p["SP1P"] if k == 2 else p.get("SP1P3", p["SP1P"])
    body = sp1 * rows + p.get("PF", 0.0) * L * (k - rows / p.get("PF_REF", 16384))
    g_s = body / L
    g_f = g_s + att_ms / LF
    e_s = e_f = 0.0
    if p.get("EXPO"):
        x = [p["X0"] + p["XR"] * s for s in parts]

        def exposed(g):
            c = [g * s / rows for s in parts]
            tot = sum(c)
            return max(0.0, max(xj - (tot - cj) for xj, cj in zip(x, c)))

        e_s, e_f = exposed(g_s), exposed(g_f)
    kh = k * p.get("H", 0.0)
    return p["SP0P"] + (L - LF) * max(g_s + e_s, kh) + LF * max(g_f + e_f, kh), parts


def _even_take(r, waiting, chunk, p):
    """Rows the head request takes under the even split, or None."""
    if not (chunk < r.left < 2 * chunk):
        return None
    take = ceil_align(-(-r.left // 2), int(p.get("TP", 8)))
    if int(p["EVEN"]) == 2 and sum(o.left for o in waiting if o is not r) >= 2 * chunk - r.left:
        return None
    if p.get("EVEN_SMART"):
        two = int(p["PART"]) + int(p.get("MIN_PART", 4096))
        if r.left - chunk >= two or r.left - take < two:
            return None
    assert chunk // 2 <= take <= chunk and r.left - take >= chunk // 2 - 8, (r.left, take)
    return take


def simulate(users, p, seed=0, convs_per_slot=1):
    rng = random.Random(seed)
    crn = bool(p.get("CRN"))
    spread = float(p.get("FIRST_SPREAD", 0.0))
    even = int(p.get("EVEN", 0))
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
    tokens_total = 0
    # Pass statistics (first = the pass holds first-turn rows).
    st = dict(first_rows=0, first_1p=0, first_1p_rows=0, first_1p_ms=0.0, lone_tail=0, lone_tail_rows=0,
              later_1p=0, later_1p_rows=0, later_1p_ms=0.0, halved_first=0, halved_later=0, even_n=0,
              first_turns=0, lone_first=0, lone_conv0=0, lone_conv1=0, first_pip=0, first_pip_rows=0, max_rows=0,
              min_sp_part=1e9, tail_sizes={})

    def send(slot, turn, when):
        nonlocal seq
        rr = random.Random((seed * 1000003 + slot) * 1009 + conv_done[slot] * 31 + turn) if crn else rng
        if turn == 1:
            rows, ctx0 = FIRST, 0
            if spread > 0:
                rows = int(round(FIRST * rr.uniform(1 - spread, 1 + spread) / 8)) * 8
            ctx[slot] = rows
        else:
            rows = max(64, int(rr.gauss(NEW, 250)))
            ctx0 = ctx[slot]
            ctx[slot] += rows
        out = OUT if p["OUT_SD"] <= 0 else max(16, int(rr.gauss(OUT, p["OUT_SD"])))
        r = Req(slot, turn, when, when + p["TOK"], rows, ctx0, ctx[slot], out)
        r.conv = conv_done[slot]
        if crn:
            r.rng = rr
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
        live = [r for r in running if r.done_fwd is None]
        run_prefill = bool(waiting)
        mid_chunk = bool(waiting) and waiting[0].left < waiting[0].rows
        if run_prefill and not mid_chunk and running and MAX_RUNNING - len(running) < slots_n:
            run_prefill = False
        if run_prefill:
            room = MAX_RUNNING - len(running)
            chunk = int(p.get('CHUNK', CHUNK))
            left, batch = chunk, []
            capped = False
            for r in waiting:
                if left == 0 or (len(batch) >= room and r.left == r.rows):
                    break
                if capped and r.left > left:
                    break  # one chunked request at a time: after a capped head only whole requests join
                take = min(r.left, left)
                if even and not batch:
                    et = _even_take(r, waiting, chunk, p)
                    if et is not None:
                        take, capped = et, True
                        st["even_n"] += 1
                batch.append((r, take))
                left -= take
            rows = chunk - left
            att = 0.0
            for r, take in batch:
                c0 = r.ctx0 + (r.rows - r.left)
                att += take * c0 + take * (take - 1) / 2
            ms, parts = pass_cost(rows, p["ATT"] * att / 1000, p)
            dt = ms / 1000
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
            # statistics
            st["max_rows"] = max(st["max_rows"], rows)
            firsts = [r for r, _ in batch if r.turn == 1]
            if len(firsts) > 1:
                for r in firsts:
                    r.shared = True
            if parts is not None and rows >= p["SP_MIN"]:
                st["min_sp_part"] = min(st["min_sp_part"], min(parts))
                halved = "PART" in p and p.get("HALVES") and len(parts) == 2 and len(pass_parts(rows, {**p, "HALVES": 0})) == 1
                if first_rows:
                    st["first_rows"] += sum(tk for r, tk in batch if r.turn == 1)
                    if len(parts) == 1:
                        st["first_1p"] += 1
                        st["first_1p_rows"] += rows
                        st["first_1p_ms"] += ms
                        if len(batch) == 1 and batch[0][1] == batch[0][0].left:
                            st["lone_tail"] += 1
                            st["lone_tail_rows"] += rows
                            st["tail_sizes"][rows] = st["tail_sizes"].get(rows, 0) + 1
                    else:
                        st["first_pip"] += 1
                        st["first_pip_rows"] += rows
                    st["halved_first"] += int(bool(halved))
                else:
                    if len(parts) == 1:
                        st["later_1p"] += 1
                        st["later_1p_rows"] += rows
                        st["later_1p_ms"] += ms
                    st["halved_later"] += int(bool(halved))
            elif first_rows:
                st["first_rows"] += sum(tk for r, tk in batch if r.turn == 1)
            t += dt
            fwd += 1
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
                r.remaining -= (r.rng or rng).choices(toks, weights=accw)[0]
                if r.remaining <= 0:
                    r.t_last = t
                    r.done_fwd = fwd
        elif running:
            fwd += 1  # nothing live: the scheduler processes the finished ones
        else:
            nxt = min(r.arrive for r in pending)
            budget["idle"] += nxt - t
            t = nxt

    for r in reqs_all:
        if r.turn == 1:
            st["first_turns"] += 1
            if not r.shared:
                st["lone_first"] += 1
                st["lone_conv0" if r.conv == 0 else "lone_conv1"] += 1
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
        dec_mean_bs=dec_bs / max(dec_steps, 1),
        stats=st,
        prompt_rows=sum(r.rows for r in reqs_all),
        tokens_total=tokens_total,
    )


def run(users, p, seeds=(0, 1, 2, 3), convs_per_slot=None):
    if convs_per_slot is None:
        convs_per_slot = 1 if users == 32 else 2
    rs = [simulate(users, p, seed=s, convs_per_slot=convs_per_slot) for s in seeds]
    keys = [k for k, v in rs[0].items() if isinstance(v, float)] + ["dec_steps"]
    out = {k: sum(r[k] for r in rs) / len(rs) for k in keys}
    for k in ("budget", "nb", "rows_b", "reqs_b"):
        out[k] = {kk: sum(r[k][kk] for r in rs) / len(rs) for kk in rs[0][k]}
    out["dec_mean_bs"] = sum(r["dec_mean_bs"] for r in rs) / len(rs)
    sk = [k for k in rs[0]["stats"] if k not in ("tail_sizes", "min_sp_part", "max_rows")]
    out["stats"] = {k: sum(r["stats"][k] for r in rs) / len(rs) for k in sk}
    out["stats"]["min_sp_part"] = min(r["stats"]["min_sp_part"] for r in rs)
    out["stats"]["max_rows"] = max(r["stats"]["max_rows"] for r in rs)
    ts = {}
    for r in rs:
        for size, n in r["stats"]["tail_sizes"].items():
            ts[size] = ts.get(size, 0) + n / len(rs)
    out["stats"]["tail_sizes"] = ts
    out["per_seed_wall"] = [r["wall"] for r in rs]
    out["per_seed_tput"] = [r["tput"] for r in rs]
    out["per_seed_rows"] = [r["prompt_rows"] for r in rs]
    out["tokens_total"] = sum(r["tokens_total"] for r in rs) / len(rs)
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
