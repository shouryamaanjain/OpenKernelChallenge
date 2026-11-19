#!/usr/bin/env python3
"""b119 analysis of the per-rank draft dumps (research/b119/shim, B119_DRAFTS=<dir>: <dir>/rank<r>.bin).

  lookup_steps.py ranks DIR                       every rank's steps identical to rank 0's (L1b), step by step
  lookup_steps.py same DIR_A DIR_B                rank 0's steps of two runs identical (strict no-op check)
  lookup_steps.py steps CLIENT_JSON DIR [--nmin N --window W]
      per call of research/b119/lookup_client.py: verify steps, output tokens, tokens per step; for calls with one
      request, the reply is replayed against the steps (anchor of step k = the reply token it must be; accepted =
      leading drafts equal to the reply) and each step is classified with an offline reference of the lookup
      (longest suffix of the history ending at the anchor, length capped at 16, >= 3, latest occurrence among equal
      lengths, LZ77 self-extension past the anchor, history = the last W tokens): "eligible" (match >= N_MIN),
      "drafts == chain" (the proposals equal the reference chain), and accepted drafts per step on eligible and
      other steps. On a run without lookup, eligible steps with drafts == chain are coincidences (baseline).
"""
import argparse
import collections
import glob
import json
import os
import re
import struct

import numpy as np


def read_bin(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i + 4 <= len(data):
        (k,) = struct.unpack_from("<i", data, i)
        if i + 4 + 8 * k > len(data):
            break
        out.append(np.frombuffer(data, dtype=np.int64, count=k, offset=i + 4))
        i += 4 + 8 * k
    return out


def ranks(a):
    paths = sorted(glob.glob(os.path.join(a.dir, "rank*.bin")), key=lambda p: int(re.findall(r"\d+", os.path.basename(p))[0]))
    base = read_bin(paths[0])
    ok = len(paths) > 1 and len(base) > 0
    for p in paths[1:]:
        other = read_bin(p)
        n = min(len(base), len(other))
        bad = [i for i in range(n) if base[i].shape != other[i].shape or not np.array_equal(base[i], other[i])]
        ok &= not bad and len(other) == len(base)
        print(f"{os.path.basename(p)}: {len(other)} steps (rank0 {len(base)}), differing {len(bad)}"
              + (f", first at step {bad[0]}: {base[bad[0]][:8].tolist()} vs {other[bad[0]][:8].tolist()}" if bad else ""))
    print(f"RANKS ({len(paths)} ranks, {len(base)} verify steps, {sum(x.size for x in base)} tokens): "
          + ("ALL IDENTICAL" if ok else "DIFFER"))


def same(a):
    x, y = read_bin(os.path.join(a.a, "rank0.bin")), read_bin(os.path.join(a.b, "rank0.bin"))
    n = min(len(x), len(y))
    bad = [i for i in range(n) if x[i].shape != y[i].shape or not np.array_equal(x[i], y[i])]
    ok = not bad and n > 0
    print(f"rank-0 steps a/b {len(x)}/{len(y)}, differing among the first {n} (the steps both runs made) {len(bad)}"
          + (f", first at step {bad[0]}: {x[bad[0]][:8].tolist()} vs {y[bad[0]][:8].tolist()}" if bad else "")
          + (f"; {abs(len(x) - len(y))} more steps in one run (requests the other run's list did not have)"
             if len(x) != len(y) else ""))
    print("STEPS", "IDENTICAL" if ok else "DIFFER")


def chain_of(hist, cap=16, block=7):
    """(match length, chain) of the reference lookup for history ``hist`` ending at the anchor."""
    h = np.asarray(hist, dtype=np.int64)
    a = len(h) - 1
    if a < 3:
        return 0, None
    cand = np.nonzero(h[:a] == h[a])[0]
    if cand.size == 0:
        return 0, None
    m = np.ones(cand.size, dtype=np.int64)
    alive = np.ones(cand.size, dtype=bool)
    for k in range(1, cap):
        idx = cand - k
        ok = alive & (idx >= 0)
        ok[ok] &= h[idx[ok]] == h[a - k]
        m += ok
        alive = ok
        if not alive.any():
            break
    best = m.max()
    if best < 3:
        return int(best), None
    p = int(cand[np.nonzero(m == best)[0].max()])
    period = a - p
    chain = []
    for j in range(block):
        idx = p + 1 + j
        chain.append(int(h[idx]) if idx <= a else chain[j - period])
    return int(best), chain


def classify(m, chain, drafts, a):
    """The candidate's substitution rule as far as the dump shows it (constants from the final tree): a step is
    eligible when the reference match reaches N_MIN; an eligible step whose proposals equal the reference chain
    counts as substituted (the tree's extra condition, the drafter's own walk being unsure, is not in the dump: a
    confident walk that proposes exactly the chain would be counted too; on a run without lookup the same count is
    the coincidence baseline)."""
    if chain is None or m < a.nmin:
        return "other"
    return "substituted" if chain == drafts else "kept"


def steps(a):
    client = json.load(open(a.client))
    st = read_bin(os.path.join(a.dir, "rank0.bin"))
    block = a.block
    tot = collections.Counter()
    print(f"{len(st)} rank-0 steps in the dump; block {block}; N_MIN {a.nmin}, W {a.window}")
    for c in client["calls"]:
        name = "+".join(c["names"])
        s0, s1 = c["steps"]
        if not c["reqs"] or s0 is None or s1 is None:
            print(f"{name:24s} no steps recorded ({c.get('error', 'no requests')[:120]})")
            continue
        res, bad = replay(c, st, block)
        toks = sum(len(r["output_ids"]) for r in c["reqs"])
        n = collections.Counter()
        for r in c["reqs"]:
            for i, drafts, acc in res[r["name"]]:
                m, ch = chain_of((r["prompt"] + r["output_ids"][: i + 1])[-a.window:])
                kind = classify(m, ch, drafts, a)
                n["rows"] += 1; n["acc"] += acc
                if kind != "other":
                    n["elig"] += 1; n["acc_elig"] += acc; n["sub"] += kind == "substituted"
        tot.update(n)
        tot["steps"] += s1 - s0; tot["tokens"] += toks; tot["bad"] += bad
        print(f"{name:24s} steps {s1 - s0:4d}  rows {n['rows']:4d}  output tokens {toks:4d}  tokens/row "
              f"{toks / max(n['rows'], 1):.2f}  eligible rows {n['elig']} (proposals == chain {n['sub']}, accepted "
              f"{n['acc_elig'] / max(n['elig'], 1):.2f}/row)  accepted {n['acc'] / max(n['rows'], 1):.2f}/row"
              + (f"  UNALIGNED ROWS {bad}" if bad else ""))
    print(f"TOTAL steps {tot['steps']}, verify rows {tot['rows']}, output tokens {tot['tokens']}, tokens per row "
          f"{tot['tokens'] / max(tot['rows'], 1):.3f}, accepted drafts per row {tot['acc'] / max(tot['rows'], 1):.3f}; "
          f"eligible rows (m >= {a.nmin}) {tot['elig']}, proposals == reference chain {tot['sub']}; unaligned rows {tot['bad']}")


def replay(call, st, block):
    """({request name: [(anchor index, proposals, accepted)]}, unaligned rows) of a call's steps. A step holds one row
    per request decoding in it; a row belongs to the request whose next anchor (the reply token at its committed
    length) is the row's first token (rows keep their relative order, which breaks ties)."""
    s0, s1 = call["steps"]
    reqs = call["reqs"]
    if not reqs or s0 is None or s1 is None:
        return None, 0
    outs = [r["output_ids"] for r in reqs]
    idx = [0] * len(reqs)
    done = [len(o) <= 1 for o in outs]
    res = {r["name"]: [] for r in reqs}
    bad = 0
    for k in range(s0, s1):
        rows = st[k].reshape(-1, block)
        used = set()
        for row in rows:
            cand = [j for j in range(len(reqs)) if not done[j] and j not in used and outs[j][idx[j]] == row[0]]
            if not cand:
                bad += 1
                continue
            j = cand[0]
            used.add(j)
            drafts = row[1:].tolist()
            i, out = idx[j], outs[j]
            acc = 0
            while acc < len(drafts) and i + 1 + acc < len(out) and drafts[acc] == out[i + 1 + acc]:
                acc += 1
            res[reqs[j]["name"]].append((i, drafts, acc))
            idx[j] = i + acc + 1
            done[j] = idx[j] >= len(out) - 1
    return res, bad


def subst(a):
    """Lookup run C against the walk-only run B (same requests): at every reply position C's step visits, C's
    proposals are compared with B's proposals at the same position (the walk there) and with the reference chain.
    substituted = differs from the walk and equals the chain (a lower bound: positions B never visited are not
    confirmed); anomaly = equals neither (the walk itself can differ in a near-tie: draft KV of decode tokens comes
    from other verify blocks in C)."""
    cc, cb = json.load(open(a.client_c)), json.load(open(a.client_b))
    sc, sb = read_bin(os.path.join(a.dir_c, "rank0.bin")), read_bin(os.path.join(a.dir_b, "rank0.bin"))
    block = a.block
    tot = collections.Counter()
    for kc, kb in zip(cc["calls"], cb["calls"]):
        name = "+".join(kc["names"])
        if not kc["reqs"] or not kb["reqs"]:
            print(f"{name:24s} skipped (request failed: {kc.get('error', kb.get('error', ''))[:120]})")
            continue
        rc, badc = replay(kc, sc, block)
        rb, badb = replay(kb, sb, block)
        n = collections.Counter()
        for r, q in zip(kc["reqs"], kb["reqs"]):
            if not r["compare"] or r["output_ids"] != q["output_ids"]:
                n["skipped_reqs"] += 1
                continue
            walk = {i: d for i, d, _ in rb[q["name"]]}
            for i, d, acc in rc[r["name"]]:
                m, ch = chain_of((r["prompt"] + r["output_ids"][: i + 1])[-a.window:])
                el = ch is not None and m >= a.nmin
                n["rows"] += 1; n["eligible"] += el; n["acc"] += acc
                if i in walk:
                    n["visited"] += 1
                    n["differs"] += d != walk[i]
                    if d != walk[i] and ch is not None and d == ch:
                        n["substituted"] += 1; n["acc_sub"] += acc
                    elif d != walk[i]:
                        n["anomaly"] += 1
                elif el and d == ch:
                    n["chain_unvisited"] += 1
        tot.update(n)
        print(f"{name:24s} rows C {n['rows']:4d}  eligible {n['eligible']:4d}  visited by B {n['visited']:4d}  "
              f"substituted {n['substituted']:4d} (accepted {n['acc_sub'] / max(n['substituted'], 1):.2f})  "
              f"chain at unvisited eligible {n['chain_unvisited']:4d}  differs from walk {n['differs']}  anomalies "
              f"{n['anomaly']}" + (f"  requests not compared {n['skipped_reqs']}" if n["skipped_reqs"] else "")
              + (f"  UNALIGNED ROWS C/B {badc}/{badb}" if badc or badb else ""))
    print(f"SUBST TOTAL: C rows {tot['rows']}, eligible (m >= {a.nmin}) {tot['eligible']}, substituted (lower bound) "
          f"{tot['substituted']}, chain at eligible positions B never visited {tot['chain_unvisited']}, anomalies "
          f"{tot['anomaly']}, accepted drafts per C row {tot['acc'] / max(tot['rows'], 1):.2f}")


ap = argparse.ArgumentParser()
sub = ap.add_subparsers(dest="cmd", required=True)
p = sub.add_parser("ranks"); p.add_argument("dir")
p = sub.add_parser("same"); p.add_argument("a"); p.add_argument("b")
p = sub.add_parser("steps"); p.add_argument("client"); p.add_argument("dir")
p.add_argument("--nmin", type=int, default=12); p.add_argument("--window", type=int, default=131072)
p.add_argument("--block", type=int, default=8)
p = sub.add_parser("subst"); p.add_argument("client_c"); p.add_argument("dir_c"); p.add_argument("client_b")
p.add_argument("dir_b"); p.add_argument("--nmin", type=int, default=12); p.add_argument("--window", type=int, default=131072)
p.add_argument("--block", type=int, default=8)
args = ap.parse_args()
{"ranks": ranks, "same": same, "steps": steps, "subst": subst}[args.cmd](args)
