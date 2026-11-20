"""CPU only: discrete-event model of the SGLang scheduler on the judge's workload, to compare prefill batching policies.

    python sched_sim.py [--users 1,4,16,32] [--policy stock | interval:N:MINBS | coalesce:ROWS:MINBS:MAXMS] [--fit]

Workload (judge JSON `shape`): closed loop, each user slot runs conversations back to back; a conversation is 13
turns, turn 1 prefills 74,160 tokens, later turns ~753 new tokens (varied), every turn outputs ~220 tokens (varied).
Server: one forward at a time. A scheduler round runs a prefill batch if requests wait and the policy admits it
(FCFS, at most 16384 rows per batch, a long prompt continues as chunks), otherwise one DFlash decode step for all
running requests (each gets 1..8 tokens, mean ~4.05). A request emits its first token when its prefill ends.
Forward costs (ms), fitted to the Nov 14 scored run (job fe6bf0cd) at 1 / 4 / 16 / 32 users:
  decode step of B requests           DEC0 + DEC1 * B
  prefill batch of R rows, R < SP_MIN  SMALL0 + SMALL1 * R      (replicated path, graphs or eager)
  prefill batch of R rows, R >= SP_MIN SP0 + SP1 * R            (sequence-parallel)
Every policy also has SGLang's min-free-slots delayer, on by default for DFlash with threshold 4 at
--max-running-requests 32: a fresh prefill waits while fewer than SLOTS request slots are free and something is
decoding (not while a long prompt is mid-chunk). Append ":slots=N" to any policy for --min-free-slots-delay N.
Policies:
  stock            prefill first, subject to the slot delayer
  interval:N:B     stock --prefill-decode-interval N --prefill-decode-interval-min-bs B (every prefill batch arms it)
  coalesce:R:B:MS  defer a prefill batch that would have fewer than R rows while at least B requests are decoding,
                   for at most MS ms after its oldest request arrived; batches of >= R rows are never deferred
Prints per load: tok/s/GPU (all prompt tokens incl. cached + outputs, / 8 GPUs), per-user e2e and p50 decode speed,
TTFT p90 of first and later turns, and prefill batch statistics.
"""
import argparse
import heapq
import random
import statistics

FIRST, NEW, OUT, TURNS = 74160, 753, 220, 13
CHUNK = 16384
SP_MIN = 4096
GPUS = 8
MAX_RUNNING = 32
# Fitted (see --fit): ms
P = dict(DEC0=11.4, DEC1=0.86, SMALL0=22.0, SMALL1=0.135, SP0=70.0, SP1=0.0378, CLIENT=35.0, ACC=4.05)
TARGET = {  # users: (tok/s/GPU, e2e tok/s/user, decode p50 tok/s/user, ttft first p90 s, ttft later p90 s)
    1: (9559, 207.5, 320.2, 5.11, 0.186),
    4: (15741, 91.1, 184.0, 12.05, 0.224),
    16: (21352, 30.4, 72.9, 46.8, 0.299),
    32: (23424, 16.9, 55.4, 101.6, 0.669),
}
STOCK_TTFT_LATER = {1: 0.226, 4: 0.26, 16: 0.355, 32: 2.81}


class Req:
    __slots__ = ("slot", "conv", "turn", "arrive", "rows", "left", "out", "remaining", "t_first", "prompt")

    def __init__(self, slot, conv, turn, arrive, rows, out, prompt):
        self.slot, self.conv, self.turn, self.arrive = slot, conv, turn, arrive
        self.rows = self.left = rows
        self.out = self.remaining = out
        self.t_first = None
        self.prompt = prompt


def accept(rng, mean):
    # 1..8 tokens per step: truncated geometric with the requested mean (q solved once per mean)
    q = accept.q.get(mean)
    if q is None:
        lo, hi = 0.01, 0.999
        for _ in range(60):
            mid = (lo + hi) / 2
            w = [mid**k for k in range(8)]
            m = sum((k + 1) * w[k] for k in range(8)) / sum(w)
            lo, hi = (mid, hi) if m < mean else (lo, mid)
        q = accept.q[mean] = (lo + hi) / 2
        accept.w = [q**k for k in range(8)]
    return rng.choices(range(1, 9), weights=accept.w)[0]


accept.q = {}


def simulate(users, convs_per_slot, policy, p=P, seed=0, verbose=False):
    rng = random.Random(seed)
    t = 0.0
    events = []  # (time, seq, req) arrivals
    seq = 0
    waiting, running = [], []
    done_convs = {s: 0 for s in range(users)}
    ctx = {s: 0 for s in range(users)}  # context tokens of the slot's live conversation

    def new_turn(slot, turn, when):
        nonlocal seq
        if turn == 1:
            rows, prompt = FIRST, FIRST
            ctx[slot] = FIRST
        else:
            rows = max(64, int(rng.gauss(NEW, 250)))
            ctx[slot] += rows
            prompt = ctx[slot]
        out = max(40, int(rng.gauss(OUT, 40)))
        ctx[slot] += out
        heapq.heappush(events, (when, seq, Req(slot, done_convs[slot], turn, when, rows, out, prompt)))
        seq += 1

    for s in range(users):
        new_turn(s, 1, 0.0)
    slots = policy[-1] if isinstance(policy[-1], dict) else {"slots": 4}
    policy = policy[:-1] if isinstance(policy[-1], dict) else policy
    min_free = slots["slots"]
    kind, n, minbs, maxms = policy[0], 0, 0, 0.0
    if kind == "interval":
        n, minbs = policy[1], policy[2]
    elif kind == "coalesce":
        n, minbs, maxms = policy[1], policy[2], policy[3]
    interval_left = 0
    ttft_first, ttft_later, dec_speed, batches = [], [], [], []
    tokens_total = 0
    busy = {"sp": 0.0, "small": 0.0, "dec": 0.0, "idle": 0.0}
    finished = 0
    total_reqs = users * convs_per_slot * TURNS
    while finished < total_reqs:
        while events and events[0][0] <= t:
            waiting.append(heapq.heappop(events)[2])
        run_prefill = bool(waiting)
        mid_chunk = bool(waiting) and waiting[0].left < waiting[0].rows
        if run_prefill and not mid_chunk and running and MAX_RUNNING - len(running) < min_free:
            run_prefill = False
        if run_prefill and kind == "interval" and interval_left > 0:
            if len(running) < minbs:
                interval_left = 0
            else:
                interval_left -= 1
                run_prefill = False
        if run_prefill and kind == "coalesce":
            rows_waiting = sum(r.left for r in waiting)
            age_ms = (t - min(r.arrive for r in waiting)) * 1000
            if rows_waiting < n and len(running) >= minbs and age_ms < maxms:
                run_prefill = False
        if run_prefill:
            budget, batch = CHUNK, []
            room = MAX_RUNNING - len(running)
            for r in waiting:
                if budget == 0 or len(batch) >= room:
                    break
                take = min(r.left, budget)
                batch.append((r, take))
                budget -= take
            rows = CHUNK - budget
            if rows >= SP_MIN:
                dt = (p["SP0"] + p["SP1"] * rows) / 1000
                busy["sp"] += dt
            else:
                dt = (p["SMALL0"] + p["SMALL1"] * rows) / 1000
                busy["small"] += dt
            t += dt
            batches.append((rows, len(batch)))
            for r, take in batch:
                r.left -= take
                if r.left == 0:
                    waiting.remove(r)
                    r.t_first = t
                    (ttft_first if r.turn == 1 else ttft_later).append(t - r.arrive + p["CLIENT"] / 1000)
                    r.remaining = r.out - 1
                    running.append(r)
            if kind == "interval":
                interval_left = n
        elif running:
            dt = (p["DEC0"] + p["DEC1"] * len(running)) / 1000
            busy["dec"] += dt
            t += dt
            for r in list(running):
                r.remaining -= accept(rng, p["ACC"])
                if r.remaining <= 0:
                    running.remove(r)
                    finished += 1
                    tokens_total += r.prompt + r.out
                    if t > r.t_first:
                        dec_speed.append((r.out - 1) / (t - r.t_first))
                    if r.turn < TURNS:
                        new_turn(r.slot, r.turn + 1, t + p["CLIENT"] / 1000)
                    else:
                        done_convs[r.slot] += 1
                        if done_convs[r.slot] < convs_per_slot:
                            new_turn(r.slot, 1, t + p["CLIENT"] / 1000)
        else:
            nxt = events[0][0]
            busy["idle"] += nxt - t
            t = nxt

    def p90(v):
        v = sorted(v)
        return v[min(len(v) - 1, int(0.9 * len(v)))]

    later_batches = [b for b in batches if b[0] < CHUNK and b[1] >= 1]
    small = [b for b in batches if b[0] < SP_MIN]
    out_tokens = sum(1 for _ in range(0))  # placeholder to keep names simple
    res = dict(
        wall=t,
        tput=tokens_total / t / GPUS,
        e2e=users * convs_per_slot * TURNS * OUT / t / users,
        dec_p50=statistics.median(dec_speed),
        ttft_first=p90(ttft_first),
        ttft_later=p90(ttft_later) if ttft_later else 0.0,
        busy=busy,
        n_batches=len(batches),
        small_batches=len(small),
        small_rows=sum(b[0] for b in small),
        sp_rows=sum(b[0] for b in batches if b[0] >= SP_MIN),
    )
    return res


def convs(users):
    return 1 if users == 32 else 2


def report(users, policy, p=P, seeds=(0, 1, 2)):
    rs = [simulate(users, convs(users), policy, p, seed=s) for s in seeds]
    avg = lambda k: sum(r[k] for r in rs) / len(rs)  # noqa: E731
    b = {k: sum(r["busy"][k] for r in rs) / len(rs) for k in rs[0]["busy"]}
    tgt = TARGET[users]
    print(
        f"c{users:<2d} wall {avg('wall'):6.1f} s  tok/s/GPU {avg('tput'):7.0f} ({tgt[0]})  e2e {avg('e2e'):6.1f} ({tgt[1]})  "
        f"decode p50 {avg('dec_p50'):6.1f} ({tgt[2]})  TTFT first p90 {avg('ttft_first'):6.2f} ({tgt[3]})  later p90 {avg('ttft_later'):5.3f} "
        f"({tgt[4]}; limit {2 * STOCK_TTFT_LATER[users]:.2f})"
    )
    print(
        f"     busy s: SP prefill {b['sp']:6.1f}  small prefill {b['small']:6.1f}  decode {b['dec']:6.1f}  idle {b['idle']:5.1f} | "
        f"small batches {avg('small_batches'):6.1f} with {avg('small_rows') / max(avg('small_batches'), 1):6.0f} rows each; rows in SP {avg('sp_rows') / 1e6:5.2f} M"
    )
    return avg("tput")


def parse_policy(s):
    parts = s.split(":")
    slots = {"slots": 4}
    if parts[-1].startswith("slots="):
        slots = {"slots": int(parts[-1][6:])}
        parts = parts[:-1]
    return _parse(parts) + (slots,)


def _parse(parts):
    if parts[0] == "stock":
        return ("stock",)
    if parts[0] == "interval":
        return ("interval", int(parts[1]), int(parts[2]))
    if parts[0] == "coalesce":
        return ("coalesce", int(parts[1]), int(parts[2]), float(parts[3]))
    raise SystemExit(f"unknown policy {parts}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--users", default="1,4,16,32")
    ap.add_argument("--policy", default="stock")
    ap.add_argument("--set", default="", help="override cost parameters, e.g. DEC0=12,SP1=0.036")
    args = ap.parse_args()
    p = dict(P)
    for kv in filter(None, args.set.split(",")):
        k, v = kv.split("=")
        p[k] = float(v)
    for pol in args.policy.split(","):
        print(f"== policy {pol}   costs {p}")
        for u in [int(x) for x in args.users.split(",")]:
            report(u, parse_policy(pol), p)


if __name__ == "__main__":
    main()
