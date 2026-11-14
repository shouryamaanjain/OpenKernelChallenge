"""D2 stress cases (rig-only): the route-row build releases the W13 token-tile packing per block of packing rounds,
and a W13 unit waits only for the block holding its pass's last item. Here the tiles are poisoned and the packer is
slowed on purpose, so a unit that waits for the wrong block reads NaN instead of the last call's (correct) bytes.

    cd /tmp && PYTHONPATH=/work/serving/wt-b/python python /work/serving/research/b29/experts_d2_cases.py \
        [--reps 3] [--grids sms,1,2,8] [--delays 2000,20000] [--cases SUBSTRING] [--save OUT.pt] [--normal-only]
    python3 experts_d2_cases.py --plan [--sms 132]      (the case arithmetic only: numpy, no torch, no GPU)

The tree must carry research/b29/d2_test_delay.diff. The delayed builds (-DTEST_PACK_ROUND_DELAY_NS=n, compiled on
first use) sleep n ns after every packing round; every case checks that their calls took at least the rounds x n
that implies, so a tree without the diff fails instead of passing trivially.
Before EVERY call token_tiles and inter_tiles are filled with 0xFF bytes (bf16 NaN). Each grid size runs on a fresh
scratch of its own: the counter-set parity is (CTA exits so far / grid size), so one ctrl array must never see two
grid sizes (the production op never changes its grid).
A case passes when every output is finite and every call of every build is bit-identical to the first call of the
normal build at that grid size. Prints one line per case, then RESULT: PASS / FAIL.
Arithmetic (route-row build, local_start 0): a launch's W experts (>= 9 routes) in order of count (desc, then id)
give items = routes x 64; round k = items [32 G k, 32 G (k + 1)); rounds per block = ceil(rounds / 32); a pass's
block = (its last item / 32 G) / rounds per block. Pass ends are route ends (multiples of 64 items), so when
32 G x rounds per block is a multiple of 64 the smallest crossing of a block boundary is one whole route.
"""

import argparse
import sys
import time
import zlib
from types import SimpleNamespace

import numpy as np

NEXP, TOPK, HD = 32, 8, 4096
MAXM = 8192  # route-row build: rows per launch
FILL = MAXM - (TOPK - 1)  # kernel LAUNCH_FILL_ROWS: a token opens a new launch once this many rows are laid out
WMIN, WMAXN = 9, 128  # W path from 9 routes; routes per W pass
ITEMS = HD // 64  # packing items per route (one 64-K chunk each)
XBLOCKS = 32  # readiness blocks per launch


# ---------------------------------------------------------------- arithmetic (mirrors build_order / prepack_x_blocks)
def plan_launch(counts, G):
    """W experts, items, rounds, blocks and every W pass's last item and block, for one launch at grid G."""
    order = sorted((e for e in range(NEXP) if counts[e] > 0), key=lambda e: (-int(counts[e]), e))
    w = [e for e in order if counts[e] >= WMIN]
    xpre = [0]
    for e in w:
        xpre.append(xpre[-1] + ITEMS * int(counts[e]))
    total, rnd = xpre[-1], 32 * G
    rounds = -(-total // rnd)
    per_block = -(-rounds // XBLOCKS) if rounds else 0
    bi = rnd * per_block
    passes = []
    for o, e in enumerate(w):
        n = int(counts[e])
        P = -(-n // WMAXN)
        for ps in range(P):
            first = xpre[o] + ITEMS * (ps * n // P)
            last = xpre[o] + ITEMS * ((ps + 1) * n // P) - 1
            blk = last // rnd // per_block
            passes.append(SimpleNamespace(o=o, e=e, n=n, ps=ps, P=P, first=first, last=last, blk=blk,
                                          d=last + 1 - blk * bi))
    return SimpleNamespace(counts=counts, w=w, routes=total // ITEMS, total=total, rnd=rnd, rounds=rounds,
                           per_block=per_block, bi=bi, nblocks=-(-rounds // per_block) if rounds else 0, passes=passes)


def kind_of(p, pl):
    if p.d == pl.bi:
        return "exact"
    if p.d <= ITEMS and p.first < p.blk * pl.bi:
        return "over"
    if p.d == pl.bi - ITEMS:
        return "under"
    return ""


def describe_pass(p, pl):
    k = kind_of(p, pl)
    where = {"exact": f"= the last item of block {p.blk}",
             "over": f"{p.d} items into block {p.blk} (its last route crosses the block {p.blk - 1} / {p.blk} boundary)",
             "under": f"one route before the end of block {p.blk}"}.get(k, f"in block {p.blk}")
    return f"pass {p.ps}/{p.P} of expert {p.e} (order {p.o}, {p.n} routes) ends at item {p.last:,} {where}"


def launches_of(ids):
    """Per-launch routes of every local expert, as the layout kernels cut the call (tokens whole, FILL rows)."""
    loc = (ids >= 0) & (ids < NEXP)
    n = loc.sum(1)
    lid = (np.cumsum(n) - n) // FILL
    out = []
    for launch in sorted(set(lid[n > 0].tolist())):
        sel = (lid == launch) & (n > 0)
        out.append(np.bincount(ids[sel][loc[sel]], minlength=NEXP))
    return out, -(-ids.shape[0] * TOPK // FILL)


# ---------------------------------------------------------------- inputs
def token_row(local, rng):
    row = np.empty(TOPK, dtype=np.int64)
    slots = rng.permutation(TOPK)
    row[slots[: len(local)]] = local
    row[slots[len(local):]] = NEXP + rng.choice(256 - NEXP, TOPK - len(local), replace=False)
    return row


def tokens_for_counts(counts, rng, pad_to=1100):
    """Tokens whose local routes give exactly these per-expert counts (one launch: at most FILL routes), up to 8 local
    routes per token, padded with tokens without a local route to more than 1,024 tokens, in random token order."""
    counts = np.asarray(counts, dtype=np.int64)
    routes = int(counts.sum())
    assert 0 < routes <= FILL
    t0 = max(int(counts.max()), -(-routes // TOPK))
    local = [[] for _ in range(t0)]
    pos = 0
    for e in rng.permutation(NEXP):  # expert e on tokens pos .. pos + n - 1 (mod t0): distinct tokens, <= 8 per token
        for j in range(int(counts[e])):
            local[(pos + j) % t0].append(int(e))
        pos += int(counts[e])
    rows = [token_row(lc, rng) for lc in local] + [token_row([], rng) for _ in range(max(0, pad_to - t0))]
    ids = np.stack(rows)
    return ids[rng.permutation(ids.shape[0])]


def all_local(T, rng):  # 8 distinct local experts per token
    base = np.arange(8)[None, :] * 4 + rng.integers(0, 4, size=(T, 8))
    return (base + rng.integers(0, 32, size=(T, 1))) % 32


def uniform(T, k_local, rng):  # exactly k_local local routes per token, the rest remote
    ids = np.zeros((T, 8), dtype=np.int64)
    for t in range(T):
        slots = rng.permutation(8)
        ids[t, slots[:k_local]] = rng.permutation(32)[:k_local]
        ids[t, slots[k_local:]] = 32 + rng.permutation(224)[: 8 - k_local]
    return ids


def counts_of(spec):
    c = np.zeros(NEXP, dtype=np.int64)
    for e, n in spec.items():
        c[e] = n
    return c


A_EXPERTS = {20: 8, 26: 5, 1: 2, 31: 1}  # A-path experts (fewer than 9 routes): active, no packing items
SIZES = [2600, 1400, 800, 500, 300, 180, 100, 60, 36, 20, 14, 10, 9]  # very different W experts
FILLER_IDS = [5, 11, 17, 23, 29, 2, 8]
FILLER_FRACTIONS = [0.30, 0.22, 0.16, 0.12, 0.09, 0.06, 0.05]
PROBE_ID = 14


def probe_counts(G, per_block, kind):
    """Counts of one launch at grid G with `per_block` rounds per block, in which a pass that is not the launch's
    last and not of the first expert in order ends `kind` (exact / over / under) of a block boundary; "half": its last
    route straddles the boundary (32 items past it: only when 32 G x per_block is an odd multiple of 32)."""
    target = 16 * G * (per_block - 0.5)  # routes: the middle of the band with this many rounds per block
    base = {e: max(WMIN, int(0.85 * target * f)) for e, f in zip(FILLER_IDS, FILLER_FRACTIONS)}
    base.update(A_EXPERTS)
    for n in range(WMIN, 4096):
        c = counts_of({**base, PROBE_ID: n})
        if c.sum() > FILL:
            break
        pl = plan_launch(c, G)
        if pl.per_block != per_block:
            continue
        for p in pl.passes:
            k = "half" if kind_of(p, pl) == "over" and p.d == ITEMS // 2 else kind_of(p, pl)
            if p.o >= 1 and p.last + 1 < pl.total and k == kind:
                return c, p
    raise RuntimeError(f"no {kind} probe for G={G}, {per_block} rounds per block")


def case_rng(name):  # inputs depend on the case name only: the same case at two grid sizes sees the same tokens
    return np.random.default_rng(zlib.crc32(name.encode()))


def build_cases(G, full_grid):
    """[(name, ids, focus pass or None)] for grid G; the full grid gets every case, small grids a subset."""
    cases = []

    def single(name, counts, focus=None):
        cases.append((name, tokens_for_counts(counts, case_rng(name)), focus))

    if full_grid:
        single("fewer items than one round (one W expert, 9 routes)", counts_of({3: 9, **A_EXPERTS}))
        r1 = G // 2 if G % 2 == 0 else G  # routes that fill whole rounds exactly
        single(f"W items fill {1 if G % 2 == 0 else 2} round(s) exactly", counts_of({3: r1, **A_EXPERTS}))
        single("one route past whole rounds", counts_of({3: r1 + 1, **A_EXPERTS}))
        for k, kind in ((1, "exact"), (1, "over"), (1, "under"), (2, "exact"), (3, "exact"), (4, "exact"),
                        (4, "over")):
            c, p = probe_counts(G, k, kind)
            single(f"{k} round(s) per block, a pass ending {kind}", c, p)
        single("32 W experts of 9-16 routes", counts_of({e: 9 + e % 8 for e in range(NEXP)}))
    else:
        k = {1: 32, 2: 16}.get(G, 8)  # a few hundred to ~1,000 W routes
        c, p = probe_counts(G, k, "exact")
        single(f"{k} rounds per block, a pass ending exact", c, p)
        single("32 W experts of 9-16 routes", counts_of({e: 9 + e % 8 for e in range(NEXP)}))
        if G == 1:  # the smallest crossing a pass can make: half a route (a 64-K chunk boundary inside the route)
            c, p = probe_counts(G, 31, "half")
            single("31 rounds per block, a pass's last route straddling a block boundary", c, p)
    sizes = counts_of({**dict(zip([4, 9, 13, 0, 27, 6, 18, 22, 15, 30, 3, 25, 12], SIZES)), **A_EXPERTS})
    single("very different sizes (late experts in late blocks)", sizes)
    single("one expert with 8,185 routes (64 passes; the most a launch holds for one expert)", counts_of({7: FILL}))
    if full_grid:
        name = "a full launch (8,192 rows), then the very different sizes"
        rng = case_rng(name)
        cases.append((name, np.concatenate([all_local(1024, rng), tokens_for_counts(sizes, rng, pad_to=0)]), None))
        name = "every slot local, 4,096 tokens"
        cases.append((name, all_local(4096, case_rng(name)), None))
        name = "4 local slots per token, 16,384 tokens"
        cases.append((name, uniform(16384, 4, case_rng(name)), None))
        name = "random routing over 256 experts, 12,000 tokens"
        rng = case_rng(name)
        cases.append((name, np.stack([rng.permutation(256)[:8] for _ in range(12000)]), None))
        name = "local routes only in the last 300 of 3,000 tokens (empty launches after)"
        sparse = np.full((3000, 8), 200, dtype=np.int64)
        sparse[2700:] = all_local(300, case_rng(name))
        cases.append((name, sparse, None))
    return cases


def arithmetic(ids, G, focus):
    """One-line arithmetic of a case, the per-launch plans, and the delay floor (sum of packing rounds)."""
    launches, allocated = launches_of(ids)
    plans = [plan_launch(c, G) for c in launches]
    rounds = sum(pl.rounds for pl in plans)
    if len(plans) == 1:
        pl = plans[0]
        s = (f"{pl.routes:,} W routes = {pl.total:,} items, {pl.rounds} round(s) of {pl.rnd:,}, "
             f"{pl.per_block} round(s)/block, {pl.nblocks} block(s)")
        if pl.passes:
            if focus is not None:
                s += "; " + describe_pass(focus, pl)
            else:
                last = pl.passes[-1]
                s += (f"; {len(pl.passes)} passes, the last (expert {last.e}, order {last.o}, {last.n} routes) "
                      f"waits on block {last.blk}")
            ex = sum(kind_of(p, pl) == "exact" for p in pl.passes[:-1])
            ov = sum(kind_of(p, pl) == "over" for p in pl.passes)
            s += f"; passes ending exactly on a block end {ex}, crossing one by <= one route {ov}"
    else:
        rng_ = lambda f: f"{min(map(f, plans))}-{max(map(f, plans))}"  # noqa: E731
        ex = sum(kind_of(p, pl) == "exact" for pl in plans for p in pl.passes[:-1])
        ov = sum(kind_of(p, pl) == "over" for pl in plans for p in pl.passes)
        s = (f"{len(plans)} launches (+{allocated - len(plans)} empty): W routes {rng_(lambda p: p.routes)}, "
             f"rounds {rng_(lambda p: p.rounds)}, rounds/block {rng_(lambda p: p.per_block)}, "
             f"blocks {rng_(lambda p: p.nblocks)}; passes ending exactly on a block end {ex}, "
             f"crossing one by <= one route {ov}")
    return s, plans, rounds


# ---------------------------------------------------------------- GPU run
def gpu_env(args):
    import torch

    sys.path.insert(0, "/work/serving/rig/bench")
    import moe_bench as B

    B.hold_gpu_lock()
    from sglang.kernels.ops.moe import muse_spark_nvfp4_experts as E
    from sglang.test import test_marlin_utils as TMU

    assert (E._MAX_ROWS_PER_LAUNCH, E._LAUNCH_FILL_ROWS, E._WIDE_PATH_MIN_TOKENS, E._MAX_ROUTES_PER_PASS,
            E.NUM_LOCAL_EXPERTS, E.TOP_K, E.HIDDEN_SIZE) == (MAXM, FILL, WMIN, WMAXN, NEXP, TOPK, HD), \
        "the op's constants changed: update this script"
    raw = []
    orig = TMU.make_nvfp4_weight_and_ref

    def recording(n, k, dtype, *a, **kw):
        p, s, g, ref = orig(n, k, dtype, *a, **kw)
        raw.append((p.clone(), s.clone(), g.clone()))
        return p, s, g, ref

    TMU.make_nvfp4_weight_and_ref = recording
    layer, post, pre = B.build_layer(NEXP, 256, HD, HD, torch.bfloat16, 0)
    TMU.make_nvfp4_weight_and_ref = orig
    w13p, w2p = E.pack_muse_spark_nvfp4_experts(
        w13=torch.stack([r[0] for r in raw[:NEXP]]), w13_scale=torch.stack([r[1] for r in raw[:NEXP]]),
        w2=torch.stack([r[0] for r in raw[NEXP:]]), w2_scale=torch.stack([r[1] for r in raw[NEXP:]]))
    s13 = (torch.stack([r[2] for r in raw[:NEXP]]).float() * 128.0).contiguous()
    s2 = (torch.stack([r[2] for r in raw[NEXP:]]).float() * 128.0).contiguous()
    postw = post._get_effective_weight().float().contiguous()
    del raw, layer
    torch.cuda.empty_cache()

    def scratch():
        rows = 2 * (E._MAX_PAIRS + 1)

        def sentinel_rows():
            return torch.full((rows, HD), E._SENTINEL, dtype=torch.int16, device="cuda").view(torch.bfloat16)

        return SimpleNamespace(
            inter=sentinel_rows(), zbuf=sentinel_rows(),
            token_tiles=torch.zeros(E._TILE_SCRATCH_BYTES, dtype=torch.uint8, device="cuda"),
            inter_tiles=torch.zeros(E._TILE_SCRATCH_BYTES, dtype=torch.uint8, device="cuda"),
            prev_routes=torch.full((2 * E._MAX_PAIRS,), NEXP, dtype=torch.uint8, device="cuda"),
            ctrl=torch.zeros(E._CTRL_INTS, dtype=torch.int32, device="cuda"))

    def delayed(n):
        return E.load_jit(
            "muse_spark_nvfp4_experts", f"route_rows_testdelay{n}", cuda_files=["muse_spark/nvfp4_experts_launch.cuh"],
            extra_cuda_cflags=[*E.get_activation_cuda_cflags(), f"-DMAXM_N={MAXM}", "-DROW_SLOTS_N=1",
                               f"-DTEST_PACK_ROUND_DELAY_NS={n}"],
            cuda_wrappers=[("forward", "muse_spark_nvfp4_experts_route_rows_forward")])

    mods = [("normal", E._jit_module(*E._variant(E._MAX_TOKENS_PER_LAUNCH + 1)), 0)]
    if not args.normal_only:
        mods += [(f"delay {n}", delayed(n), n) for n in args.delays]

    def forward(mod, scr, G, x, ids, w):
        T = x.shape[0]
        table = torch.empty(E._route_table_ints(T), dtype=torch.int32, device="cuda")
        out = torch.empty_like(x)
        scr.token_tiles.fill_(0xFF)
        scr.inter_tiles.fill_(0xFF)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        mod.forward(x, ids, w, table, w13p, w2p, s13, s2, postw, scr.inter, scr.zbuf, scr.token_tiles,
                    scr.inter_tiles, scr.prev_routes, scr.ctrl, out, 0, G)
        torch.cuda.synchronize()
        return out, time.perf_counter() - t0

    def inputs(name, ids_np):
        T = ids_np.shape[0]
        g = torch.Generator(device="cuda").manual_seed(zlib.crc32(name.encode()))
        x = pre(torch.randn((T, HD), device="cuda", dtype=torch.bfloat16, generator=g)).contiguous()
        w = torch.rand((T, 8), device="cuda", generator=g) + 0.1
        w = (w / w.sum(-1, keepdim=True)).float().contiguous()
        return x, torch.from_numpy(ids_np).to(device="cuda", dtype=torch.int32).contiguous(), w

    sms = min(torch.cuda.get_device_properties(0).multi_processor_count, E._MAX_CTAS)
    return SimpleNamespace(torch=torch, sms=sms, scratch=scratch, mods=mods, forward=forward, inputs=inputs,
                           device=torch.cuda.get_device_name(0), free=torch.cuda.empty_cache)


def bad_rows(env, out, ref):
    t = env.torch
    nonfinite = (~t.isfinite(out.float())).any(dim=1)
    differ = (out != ref).any(dim=1) if ref is not None else t.zeros_like(nonfinite)
    return nonfinite.nonzero().flatten().tolist(), (differ & ~nonfinite).nonzero().flatten().tolist()


def explain(rows, ids_np, plans):
    """Which launches / experts / passes the bad rows route to (first few)."""
    loc = (ids_np >= 0) & (ids_np < NEXP)
    n = loc.sum(1)
    lid = (np.cumsum(n) - n) // FILL
    seen = []
    for r in rows[:64]:
        if n[r] == 0:
            seen.append(f"token {r} (no local route)")
            continue
        pl = plans[lid[r]]
        for e in ids_np[r][loc[r]]:
            bl = sorted({p.blk for p in pl.passes if p.e == e})
            bls = "A path" if not bl else f"block {bl[0]}" if len(bl) == 1 else f"blocks {bl[0]}-{bl[-1]}"
            tag = f"launch {lid[r]} expert {e} ({int(pl.counts[e])} routes, {bls})"
            if tag not in seen:
                seen.append(tag)
    return "; ".join(seen[:6])


def run(args, env):
    grids = [env.sms if g == "sms" else int(g) for g in args.grids.split(",")]
    print(f"device {env.device}, {env.sms} CTAs per launch at full grid; builds: "
          f"{', '.join(m[0] for m in env.mods)}; {args.reps} calls each; token and inter tiles poisoned (0xFF) "
          f"before every call; grids {grids}")
    ok_all, nfail, refs, saved = True, 0, {}, {}
    for G in grids:
        cases = [c for c in build_cases(G, G == env.sms) if args.cases is None or args.cases in c[0]]
        scr = env.scratch()
        for name, ids_np, focus in cases:
            arith, plans, rounds = arithmetic(ids_np, G, focus)
            x, ids, w = env.inputs(name, ids_np)
            ref, parts, ok, notes = None, [], True, []
            for label, mod, n in env.mods:
                same = fin = 0
                times = []
                for _ in range(args.reps):
                    out, dt = env.forward(mod, scr, G, x, ids, w)
                    times.append(dt)
                    nonf, diff = bad_rows(env, out, ref)
                    if ref is None and not nonf:
                        ref = out
                    fin += not nonf
                    same += not nonf and not diff
                    if nonf or diff:
                        notes.append(f"{label}: {len(nonf)} non-finite rows, {len(diff)} finite rows differ: "
                                     f"{explain(nonf + diff, ids_np, plans)}")
                floor = rounds * n * 1e-9
                armed = n == 0 or floor < 1e-4 or min(times) >= 0.9 * floor
                if not armed:
                    notes.append(f"{label}: calls took {min(times) * 1e3:.2f} ms < the {floor * 1e3:.2f} ms its "
                                 f"{rounds} packing rounds x {n} ns imply: is d2_test_delay.diff applied?")
                ok &= fin == args.reps and same == args.reps and armed
                parts.append(f"{label} {same}/{args.reps} = {min(times) * 1e3:.2f} ms"
                             + (f" (floor {floor * 1e3:.2f})" if n else ""))
            ok_all &= ok
            nfail += not ok
            print(f"[G={G}] {name}: {arith} | {'; '.join(parts)} | {'PASS' if ok else 'FAIL'}", flush=True)
            for note in notes[:8]:
                print(f"      {note}")
            if ref is not None:
                refs.setdefault(name, {})[G] = ref.cpu()
                saved[f"{name} [G={G}]"] = refs[name][G]
            del x, ids, w, ref
        del scr
        env.free()
    cross = [(name, G, bool(env.torch.equal(r[G], r[env.sms]))) for name, r in refs.items() for G in r
             if G != env.sms and env.sms in r]
    if cross:
        same = sum(c[2] for c in cross)
        print(f"cross-grid (informational): {same} of {len(cross)} small-grid outputs bit-identical to the full grid"
              + "".join(f"; differs: {c[0]} [G={c[1]}]" for c in cross if not c[2]))
    if args.save:
        env.torch.save(saved, args.save)
        print("saved", args.save, len(saved), "outputs (normal build; compare trees with rig/tests/experts_rows_cases.py "
              "--diff)")
    print("RESULT:", "PASS" if ok_all else f"FAIL ({nfail} case(s))")
    return ok_all


def plan_main(args):
    grids = [args.sms if g == "sms" else int(g) for g in args.grids.split(",")]
    for G in grids:
        for name, ids_np, focus in build_cases(G, G == args.sms):
            if args.cases is None or args.cases in name:
                arith, _, rounds = arithmetic(ids_np, G, focus)
                print(f"[G={G}] {name} ({ids_np.shape[0]:,} tokens): {arith}; delay floor "
                      + ", ".join(f"{rounds * n / 1e6:.2f} ms at {n}" for n in args.delays))


def parse(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--plan", action="store_true", help="print the case arithmetic only (no torch, no GPU)")
    ap.add_argument("--sms", type=int, default=132, help="--plan: the full grid size")
    ap.add_argument("--grids", default="sms,1,2,8")
    ap.add_argument("--delays", default="2000,20000", type=lambda s: [int(v) for v in s.split(",")])
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--cases", default=None, help="run only cases whose name contains this")
    ap.add_argument("--save", default=None)
    ap.add_argument("--normal-only", action="store_true", help="only the normal build (e.g. a reference tree)")
    return ap.parse_args(argv)


if __name__ == "__main__":
    a = parse()
    if a.plan:
        plan_main(a)
    else:
        import torch

        env = gpu_env(a)
        with torch.inference_mode():
            sys.exit(0 if run(a, env) else 1)
