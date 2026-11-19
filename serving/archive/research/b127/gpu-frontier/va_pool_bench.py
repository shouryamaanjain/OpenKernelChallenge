"""Row pooling: cost of extra 8-query verify-attention TILES at a constant total of rows (gpu-frontier, Nov 19).

Run inside okc-serve (judge image), alone on the GPU (inside rig/gpu_slot.sh, no server up):
    cd /tmp && PYTHONPATH=/work/serving/research/b127/assembler/tree-cand27/python \
        python /work/serving/research/b127/gpu-frontier/va_pool_bench.py [--batches 1,4,16,22,32] [--ctx 74000,80000]
    ... --dry       index construction only, on the CPU (no kernel, no GPU)

The kernel (muse_spark_verify_attention, tonight's tree) takes one 8-row block per "request" (a TILE). Pooling
hands a request a ragged width w; it then needs ceil(w / 8) tiles, the later ones continuation tiles of the SAME
request (positions p+8.., the same prefix KV in the page table). Per batch B (requests) and tile count T >= B:
  shared:  T - B extra tiles are continuation tiles of requests 0, 1, ... (same page-table row, same prefix KV)
  distinct: T independent requests (extra tiles have their own contexts; no KV reuse) = today's kernel at T requests
The judge's layer mix: 62 layers, 16 full (no RoPE, window 0) + 46 sliding (window 2048, RoPE), one rank's shapes
(16 q heads, 2 KV heads, head 64, e4m3 KV, page size 1, page tables 131,072 wide). Every layer has its own cache
(so L2 is cold for each call as in a real step, whose other kernels stream hundreds of MB between attention calls).
Two CUDA graphs per case: the 16 full calls, the 46 sliding calls; median over --reps replays, us per decode STEP.
The plan (kernel, clusters, cluster size) is the one the model would pick for T requests.
"""

import argparse
import fcntl
import statistics
import sys
import time

import torch

HQ, HKV, D, L = 16, 2, 64, 8
WIDTH = 131072
EPS = 1e-5
SCALING = D**-0.5 * 5.4730064863875
N_FULL, N_SLIDE, WINDOW = 16, 46, 2048
SLIDE_KEEP = 4096  # sliding caches hold the last SLIDE_KEEP prefix positions of each request (window is 2048)


def layout(B, T, ctx_lo, ctx_hi, shared, seed):
    """Per tile: request id, prefix length, tile index within its request. Returns (tiles, lens of the requests)."""
    g = torch.Generator().manual_seed(seed)
    n_req = B if shared else T
    lens = torch.randint(ctx_lo, ctx_hi + 1, (n_req,), generator=g).tolist()
    tiles = []
    if shared:
        k = [1] * B
        for e in range(T - B):
            k[e % B] += 1
        for r in range(B):
            for j in range(k[r]):
                tiles.append((r, lens[r], j))
    else:
        tiles = [(r, lens[r], 0) for r in range(T)]
    return tiles, lens


def build_tables(tiles, lens, dev, sliding, scatter, seed):
    """page_table [T, WIDTH] int32, cache_loc [8T] int64, cache_seqlens [T] int32, positions [8T] int64, rows needed.

    Full layers: request r's prefix occupies a contiguous slot run (or a random permutation of it with --scatter);
    its tiles' new rows follow at the end of the cache. Sliding layers: only the last SLIDE_KEEP prefix positions
    get real slots (the rest map to slot 0 and are never read: the window is 2048).
    """
    n_req = len(lens)
    max_tiles = max(j for _, _, j in tiles) + 1
    keep = [min(SLIDE_KEEP, n) if sliding else n for n in lens]
    base, off = [], 1
    for n in keep:
        base.append(off)
        off += n
    new_base = off
    new_off = {}
    nxt = new_base
    for r, _, j in tiles:
        new_off[(r, j)] = nxt
        nxt += L
    rows = nxt + 16
    T = len(tiles)
    table = torch.zeros(T, WIDTH, dtype=torch.int32)
    loc = torch.zeros(T * L, dtype=torch.int64)
    seqlens = torch.zeros(T, dtype=torch.int32)
    positions = torch.zeros(T * L, dtype=torch.int64)
    gen = torch.Generator().manual_seed(seed + 1)
    perm_cache = {}
    for t, (r, n, j) in enumerate(tiles):
        if r not in perm_cache:
            row = torch.zeros(WIDTH, dtype=torch.int32)
            slots = torch.arange(base[r], base[r] + keep[r], dtype=torch.int32)
            if scatter:
                slots = slots[torch.randperm(keep[r], generator=gen)]
            row[n - keep[r] : n] = slots
            for jj in range(max_tiles):
                if (r, jj) in new_off:
                    p0 = n + L * jj
                    row[p0 : p0 + L] = torch.arange(new_off[(r, jj)], new_off[(r, jj)] + L, dtype=torch.int32)
            perm_cache[r] = row
        table[t] = perm_cache[r]
        p0 = n + L * j
        loc[t * L : (t + 1) * L] = torch.arange(new_off[(r, j)], new_off[(r, j)] + L)
        seqlens[t] = p0 + L
        positions[t * L : (t + 1) * L] = torch.arange(p0, p0 + L)
    return table.to(dev), loc.to(dev), seqlens.to(dev), positions.to(dev), rows


def cos_sin_cache(dev):
    inv = 1.0 / (10000.0 ** (torch.arange(0, D, 2, dtype=torch.float32) / D))
    f = torch.outer(torch.arange(WIDTH, dtype=torch.float32), inv)
    return torch.cat([f.cos(), f.sin()], dim=-1).to(dev).contiguous()


def rand_e4m3(rows, dev, g):
    # random e4m3 bit patterns with |x| < 2 (no NaN / inf): magnitude bits < 0x40, random sign
    bits = torch.randint(0, 0x40, (rows, HKV * D), generator=g, device=dev, dtype=torch.uint8)
    sign = torch.randint(0, 2, (rows, HKV * D), generator=g, device=dev, dtype=torch.uint8) << 7
    return (bits | sign).view(torch.float8_e4m3fn)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="1,4,16,22,32")
    ap.add_argument("--factors", default="1.25,1.28,1.5")
    ap.add_argument("--ctx", default="74000,80000")
    ap.add_argument("--reps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--scatter", action="store_true")
    ap.add_argument("--no-distinct", action="store_true")
    ap.add_argument("--dry", action="store_true")
    args = ap.parse_args()
    ctx_lo, ctx_hi = (int(x) for x in args.ctx.split(","))
    batches = [int(x) for x in args.batches.split(",")]
    factors = [float(x) for x in args.factors.split(",")]

    def tile_counts(B):
        ts = [B]
        for f in factors:
            t = max(B + 1, round(f * B)) if B > 1 else 2
            if t not in ts and t <= 56:
                ts.append(t)
        return ts

    if args.dry:
        for B in batches:
            for T in tile_counts(B):
                for shared in (True, False):
                    tiles, lens = layout(B, T, ctx_lo, ctx_hi, shared, args.seed)
                    for sliding in (False, True):
                        tb, loc, sl, pos, rows = build_tables(tiles, lens, "cpu", sliding, args.scatter, args.seed)
                        # every tile's own new rows must be in its table at its positions; seqlens end at its block
                        ok = all(int(tb[t, int(pos[t * L + i])]) == int(loc[t * L + i]) for t in range(len(tiles))
                                 for i in range(L))
                        ok &= all(int(sl[t]) == int(pos[t * L + L - 1]) + 1 for t in range(len(tiles)))
                        print(f"dry B{B} T{T} {'shared' if shared else 'distinct'} {'slide' if sliding else 'full'}: "
                              f"rows {rows:,} tables ok {ok}")
        return

    lock = open("/work/.gpu.lock", "w")
    t0 = time.time()
    while True:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            break
        except OSError:
            if time.time() - t0 > 60:
                print("GPU lock held by someone else (a server is up?): abort")
                sys.exit(3)
            time.sleep(1)
    from sglang.kernels.ops.attention import muse_spark_verify_attention as VA

    dev = torch.device("cuda", 0)
    g = torch.Generator(device=dev).manual_seed(args.seed)
    cs = cos_sin_cache(dev)
    max_t = max(max(tile_counts(B)) for B in batches)
    # caches sized for the largest case (max_t independent requests at ctx_hi), one per layer
    full_rows = 1 + max_t * ctx_hi + L * max_t + 64
    slide_rows = 1 + max_t * SLIDE_KEEP + L * max_t + 64
    print(f"allocating caches: full {N_FULL} x {full_rows:,} rows, sliding {N_SLIDE} x {slide_rows:,} rows "
          f"({(N_FULL * full_rows + N_SLIDE * slide_rows) * 2 * HKV * D / 2**30:.1f} GiB)")
    full_c = [(rand_e4m3(full_rows, dev, g), rand_e4m3(full_rows, dev, g)) for _ in range(N_FULL)]
    slide_c = [(rand_e4m3(slide_rows, dev, g), rand_e4m3(slide_rows, dev, g)) for _ in range(N_SLIDE)]
    torch.cuda.synchronize()

    def run_case(B, T, shared):
        tiles, lens = layout(B, T, ctx_lo, ctx_hi, shared, args.seed + B)
        res = {}
        for kind, caches, window in (("full", full_c, 0), ("slide", slide_c, WINDOW)):
            tb, loc, sl, pos, rows = build_tables(tiles, lens, dev, kind == "slide", args.scatter, args.seed + B)
            assert rows <= caches[0][0].shape[0], (rows, caches[0][0].shape)
            plan = VA.verify_attention_plan(T, window, HKV, 1 << (WIDTH - 1).bit_length(), dev)
            if plan is None:
                res[kind] = (float("nan"), None, False, 0.0)
                continue
            qkv = (torch.randn(T * L, (2 * HQ + 2 * HKV) * D, generator=g, device=dev) * 1.5).to(torch.bfloat16)

            def call(kc, vc):
                return VA.muse_spark_verify_attention(
                    qkv=qkv, positions=pos, cos_sin_cache=cs if window else None, cache_seqlens=sl, page_table=tb,
                    cache_loc=loc, k_cache=kc, v_cache=vc, plan=plan, window=window, qk_scale=SCALING, eps=EPS)

            out = call(*caches[0])
            torch.cuda.synchronize()
            finite = bool(torch.isfinite(out.float()).all())
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                for kc, vc in caches:
                    call(kc, vc)
            for _ in range(3):
                graph.replay()
            times = []
            for _ in range(args.reps):
                torch.cuda.synchronize()
                a = time.perf_counter()
                graph.replay()
                torch.cuda.synchronize()
                times.append((time.perf_counter() - a) * 1e6)
            del graph
            res[kind] = (statistics.median(times), plan, finite, statistics.pstdev(times))
        return res

    with torch.inference_mode():
        # warm-up: JIT load and first launches
        run_case(1, 1, True)
        print(f"# ctx per request U[{ctx_lo},{ctx_hi}], {'scattered' if args.scatter else 'contiguous'} slots; "
              f"us per decode step (16 full + 46 sliding calls); reps {args.reps}, median")
        print(f"{'B':>3} {'T':>3} {'T/B':>5} {'variant':8} {'full':>8} {'slide':>8} {'total':>8} {'d_total':>8} "
              f"{'per+tile':>8}  plan full | plan slide")
        for B in batches:
            base = None
            for T in tile_counts(B):
                for shared in ((True,) if (T == B or args.no_distinct) else (True, False)):
                    r = run_case(B, T, shared)
                    f, s = r["full"][0], r["slide"][0]
                    tot = f + s
                    if base is None:
                        base = tot
                    d = tot - base
                    per = d / (T - B) if T > B else 0.0

                    def pl(x):
                        p = x[1]
                        return "None" if p is None else f"k{p.kernel} c{p.num_clusters}x{p.cluster_size}"

                    v = "today" if T == B else ("shared" if shared else "distinct")
                    print(f"{B:3d} {T:3d} {T / B:5.2f} {v:8} {f:8.1f} {s:8.1f} {tot:8.1f} {d:8.1f} {per:8.1f}  "
                          f"{pl(r['full'])} | {pl(r['slide'])}  finite {r['full'][2] and r['slide'][2]} "
                          f"sd {r['full'][3]:.1f}/{r['slide'][3]:.1f}")
                    sys.stdout.flush()


if __name__ == "__main__":
    main()
