"""Random call sequences into the expert op on one scratch (rig-only, single GPU): hangs and state carried between calls.

    cd /tmp && PYTHONPATH=<tree>/python python /work/serving/rig/tests/experts_sequence_fuzz.py [--minutes 10] [--seed 0]
The persistent expert kernel keeps state from call to call (two control-counter sets by call parity, sentinel rows in
two scratch copies restored by the next call of the same parity, the route-row layout's tables). A server mixes
calls of every build (8-token and 32-token decode builds, the wide build, route-row launches) with masked ids
(lending's donors), calls on a few experts at local_start 0 (lending's borrowers), empty calls and, in trees with
decode replicas, tables that change in place. This test draws such sequences at random and checks two things:
  - no call hangs: every call must finish within --timeout seconds (the stream is polled, so a hang is reported
    with the last calls instead of blocking forever);
  - no call's result depends on what ran before it: a fixed set of reference calls, recorded at the start, is
    replayed at random points and must come back BIT-IDENTICAL.
Written after the Nov 16 scored run of patch-U hung on the judge (research/b68/hang.md, recipe R3).
"""
import argparse
import sys
import time

import numpy as np
import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H, R = 32, 256, 4096, 8
ap = argparse.ArgumentParser()
ap.add_argument("--minutes", type=float, default=10)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--timeout", type=float, default=20)
ap.add_argument("--max-rows", type=int, default=20000)
ap.add_argument("--refs", type=int, default=24)
# Two trees on the same sequence (same --seed and --calls): --hash-out with one, --hash-check with the other; every
# call's output must then be BIT-IDENTICAL across the trees (for kernel edits that must not change a result).
ap.add_argument("--calls", type=int, default=0, help="stop after this many calls instead of --minutes")
ap.add_argument("--hash-out", default=None)
ap.add_argument("--hash-check", default=None)
args = ap.parse_args()
B.hold_gpu_lock()
from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E  # noqa: E402
from sglang.test import test_marlin_utils as TMU  # noqa: E402

replicas = hasattr(E, "REPLICA_TABLE_INTS")
raw = []
orig = TMU.make_nvfp4_weight_and_ref


def recording(n, k, dtype, *a, **kw):
    p, s, g, ref = orig(n, k, dtype, *a, **kw)
    raw.append((p.clone(), s.clone(), g.clone()))
    return p, s, g, ref


TMU.make_nvfp4_weight_and_ref = recording
dtype = torch.bfloat16
layer, post, pre = B.build_layer(L, G, H, H, dtype, 0)
TMU.make_nvfp4_weight_and_ref = orig
w13p, w2p = E.pack_muse_spark_nvfp4_experts(
    w13=torch.stack([r[0] for r in raw[:L]]), w13_scale=torch.stack([r[1] for r in raw[:L]]),
    w2=torch.stack([r[0] for r in raw[L:]]), w2_scale=torch.stack([r[1] for r in raw[L:]]))
s13 = (torch.stack([r[2] for r in raw[:L]]).float() * 128.0).contiguous()
s2 = (torch.stack([r[2] for r in raw[L:]]).float() * 128.0).contiguous()
postw = post._get_effective_weight().float().contiguous()
del raw, layer
if replicas:  # 4 more bank rows (copies: which weights a row holds does not matter here)
    w13p, w2p = torch.cat([w13p, w13p[3:7]]).contiguous(), torch.cat([w2p, w2p[3:7]]).contiguous()
    s13, s2 = torch.cat([s13, s13[3:7]]).contiguous(), torch.cat([s2, s2[3:7]]).contiguous()
prompt = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
decode = np.load("/work/serving/rig/real/analysis/routes_night1.npy", mmap_mode="r")
rng = np.random.default_rng(args.seed)
gen = torch.Generator(device="cpu").manual_seed(args.seed)
x_base = pre(torch.randn((args.max_rows, H), generator=gen).to(device="cuda", dtype=dtype)).contiguous()
w_base = torch.rand((args.max_rows, 8), generator=gen).to("cuda") + 0.1
w_base = (w_base / w_base.sum(-1, keepdim=True)).float().contiguous()


def inputs(T):
    return x_base[:T], w_base[:T]


def draw():
    """One call: (kind, ids [T, 8] int64 numpy, local_start, table or None)."""
    band = rng.choice(["rows8", "rows32", "full", "route"], p=[0.3, 0.25, 0.25, 0.2])
    T = int({"rows8": rng.integers(1, 9), "rows32": rng.integers(9, 33), "full": rng.integers(33, 1025),
             "route": rng.choice([rng.integers(1025, 2049), rng.integers(2049, 9001), rng.integers(9001, args.max_rows + 1)],
                                 p=[0.45, 0.45, 0.10])}[band])
    T = int(rng.choice([8, 16, 24, 32, 64, 128, 256, T], p=[0.06, 0.05, 0.03, 0.05, 0.03, 0.04, 0.04, 0.70]))
    kind = rng.choice(["recorded", "random", "masked", "borrowed", "none", "one"], p=[0.45, 0.12, 0.2, 0.15, 0.04, 0.04])
    rank = int(rng.integers(0, R))
    src = decode if T <= 256 and rng.random() < 0.7 else prompt
    s = int(rng.integers(0, src.shape[0] - T))
    ids = np.asarray(src[s : s + T, int(rng.integers(1, 61)), :]).astype(np.int64)
    local_start = L * rank
    if kind == "random":
        ids = np.stack([rng.permutation(G)[:8] for _ in range(min(T, 512))])
        ids = np.resize(ids, (T, 8))
    elif kind == "masked":  # a donor: some experts' routes leave for rows with index % 8 below a split
        for e in rng.choice(np.arange(local_start, local_start + L), size=int(rng.integers(1, 5)), replace=False):
            split = int(rng.integers(1, 9))
            ids[(ids == e) & ((np.arange(T) % 8) < split)[:, None]] = -1 if rng.random() < 0.5 else -2
    elif kind == "borrowed":  # a borrower's extra call: one or two experts at local_start 0, padding slots all -1
        n = int(rng.integers(1, 3))
        taken = rng.random(T) < rng.uniform(0.3, 1.0)
        out = np.full((T, 8), -1, dtype=np.int64)
        for j in range(n):
            has = taken & (rng.random(T) < (1.0 if j == 0 else 0.4))
            out[has, j] = j
        ids, local_start = out, 0
    elif kind == "none":
        ids = (ids % (G - L)) + L
        local_start = 0
    elif kind == "one":
        ids = np.where(ids // L == rank, (ids + 64) % G, ids)
        ids[:, 0] = local_start + int(rng.integers(0, L))
    table = None
    if replicas and T <= 1024 and kind in ("recorded", "random") and rng.random() < 0.6:
        slots = int(rng.integers(1, 5))
        t = np.zeros(E.REPLICA_TABLE_INTS, dtype=np.int32)
        hosted = [0] * R
        n = 0
        for e in rng.permutation(G):
            h = int(rng.integers(0, R))
            if h == e // L or hosted[h] >= slots or n >= R * slots:
                continue
            t[1 + n] = int(e) | h << 8 | (L + hosted[h]) << 16
            hosted[h] += 1
            n += 1
        t[0] = n
        table = t
    return f"{kind} T={T} rank={local_start // L}" + (" table" if table is not None else ""), ids, local_start, table


tab = torch.zeros(E.REPLICA_TABLE_INTS, dtype=torch.int32, device="cuda") if replicas else None


def call(case):
    name, ids_np, local_start, table = case
    T = ids_np.shape[0]
    x, w = inputs(T)
    ids = torch.from_numpy(ids_np).to(device="cuda", dtype=torch.int32).contiguous()
    extra = {}
    if replicas:
        tab.zero_() if table is None else tab.copy_(torch.from_numpy(table))  # in place, as a server's layer does
        extra["replica_table"] = tab
    out = E.muse_spark_nvfp4_experts(hidden_states=x, topk_ids=ids, topk_weights=w, w13=w13p, w2=w2p, w13_scale=s13,
                                     w2_scale=s2, post_norm_weight=postw, local_start=local_start, **extra)
    done = torch.cuda.Event()
    done.record()
    t0 = time.perf_counter()
    while not done.query():
        if time.perf_counter() - t0 > args.timeout:
            return None
        time.sleep(0.0002 if T <= 1024 else 0.001)
    return out


import hashlib  # noqa: E402

hashes = []
want_hashes = [line.split()[0] for line in open(args.hash_check)] if args.hash_check else None


def digest(t):
    return hashlib.blake2b(t.contiguous().view(torch.uint8).cpu().numpy().tobytes(), digest_size=12).hexdigest()


history = []
with torch.inference_mode():
    refs = []
    for _ in range(args.refs):
        case = draw()
        out = call(case)
        assert out is not None, f"a reference call hung: {case[0]}"
        refs.append((case, out.clone()))
    print(f"tree with replicas: {replicas}; {len(refs)} reference calls recorded: " + "; ".join(c[0][0] for c in refs[:8]) + " ...", flush=True)
    t_end = time.time() + 60 * args.minutes
    n = replays = 0
    counts = {}
    last = time.time()
    while (n < args.calls) if args.calls else (time.time() < t_end):
        if rng.random() < 0.1:
            case, want = refs[int(rng.integers(0, len(refs)))]
            got = call(case)
            replays += 1
        else:
            case, want = draw(), None
            got = call(case)
        n += 1
        history.append(case[0])
        counts[case[0].split()[0]] = counts.get(case[0].split()[0], 0) + 1
        if got is None:
            print(f"HANG at call {n}: {case[0]}; the calls before it, oldest first: {history[-12:]}", flush=True)
            sys.exit(1)
        if not bool(torch.isfinite(got.float()).all()):
            print(f"NOT FINITE at call {n}: {case[0]}; before: {history[-6:]}", flush=True)
            sys.exit(1)
        if args.hash_out or want_hashes is not None:
            hashes.append(digest(got))
            if want_hashes is not None and (n > len(want_hashes) or hashes[-1] != want_hashes[n - 1]):
                print(f"TREE MISMATCH at call {n}: {case[0]} differs from the other tree's output; before: {history[-8:]}", flush=True)
                sys.exit(1)
        if want is not None and not torch.equal(got, want):
            bad = int((got != want).any(dim=1).sum())
            print(f"MISMATCH at call {n}: replay of {case[0]} differs in {bad} rows; before: {history[-8:]}", flush=True)
            sys.exit(1)
        if time.time() - last > 120:
            last = time.time()
            print(f"  {n} calls, {replays} replays identical so far", flush=True)
if args.hash_out:
    with open(args.hash_out, "w") as f:
        f.writelines(f"{h} {name}\n" for h, name in zip(hashes, history))
tree = f" | {n} outputs bit-identical to the other tree's" if want_hashes is not None else ""
print(f"RESULT: {n} calls in {args.minutes} min, no hang, {replays} reference replays bit-identical{tree} | calls by kind: {counts}")
