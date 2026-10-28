# PA variants: merged vs sequential owners, bucket counts; batch-1 chunk sorting.
import torch, statistics, math, sys, os
sys.path.insert(0, "/work/muse_attention_decode/scratch")
from gbig_src import GBIG_SRC
from torch.utils.cpp_extension import load_inline
m = load_inline("gbig_t3", cpp_sources="void run(torch::Tensor pt, torch::Tensor kc, torch::Tensor vc, int64_t chunk, int64_t ctas_per_req, int64_t depth, int64_t occ, torch::Tensor sink);",
                cuda_sources=GBIG_SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
dev = "cuda"
def make(batch, ctx=80000, seed=1, spread=True):
    g = torch.Generator(device=dev).manual_seed(seed)
    longest = math.ceil(ctx * 1.075) if spread else ctx
    u = torch.rand((batch,), generator=g, device=dev)
    seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest) if spread else torch.full((batch,), ctx, device=dev)
    max_pages = longest + 1
    total = batch * max_pages
    perm = torch.randperm(total, generator=g, device=dev).to(torch.int32)
    pp = (seq + 1).tolist(); off = 0; lists = []
    for b in range(batch):
        lists.append(perm[off:off + pp[b]].clone()); off += pp[b]
    kc = torch.randint(0, 120, (total, 128), dtype=torch.uint8, device=dev)
    vc = torch.randint(0, 120, (total, 128), dtype=torch.uint8, device=dev)
    return lists, kc, vc, total
flush = torch.ones(96 << 20, dtype=torch.float32, device=dev)
sink = torch.zeros(4, device=dev)
def tm(fn, reps=21):
    ts = []
    for r in range(reps):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts[3:])
def table(per_cta, cpr, nb):
    chunk = max(int(t.numel()) for t in per_cta)
    chunk = (chunk + 63) // 64 * 64
    pt = torch.full((nb, cpr * chunk), -1, dtype=torch.int32, device=dev)
    for i, t in enumerate(per_cta):
        b, q = divmod(i, cpr)
        pt[b, q * chunk: q * chunk + t.numel()] = t
    return pt, chunk
def bucket_sort(t, nbk, total):
    sh = 0
    while (total >> sh) >= nbk: sh += 1
    return t[torch.sort((t >> sh).long(), stable=True).indices]
def pa(lists, N, nbk, total, seq_owner=False):
    R = sum(int(l.numel()) for l in lists); D = -(-R // N)
    allc = torch.cat(lists)
    owner = torch.cat([torch.full((l.numel(),), b, device=dev) for b, l in enumerate(lists)])
    out = []
    for c in range(N):
        t = allc[c * D:(c + 1) * D]; o = owner[c * D:(c + 1) * D]
        if seq_owner:
            parts = [bucket_sort(t[o == ob], nbk, total) for ob in torch.unique(o).tolist()]
            out.append(torch.cat(parts) if parts else t)
        else:
            out.append(bucket_sort(t, nbk, total) if nbk else t)
    return out
def run_set(batch, N, variants, nbytes):
    cpr = N // batch if N % batch == 0 else None
    for name, pc in variants.items():
        if cpr is None:
            pt, chunk = table(pc, N, 1); cprr, nb = N, 1
            # flatten into a single row of N chunks
        else:
            pt, chunk = table(pc, cpr, batch); cprr = cpr
        for depth in (3, 2):
            t = tm(lambda: m.run(pt, kc, vc, chunk, cprr, depth, 2, sink))
            print(f"B={batch} N {N} {name:24s} depth {depth}: {t:7.1f} us  {nbytes / t / 1e6:5.2f} TB/s", flush=True)
for batch in (32, 16):
    lists, kc, vc, total = make(batch)
    rows = sum(int(l.numel()) for l in lists); nbytes = rows * 256
    N = 256; cpr = N // batch
    def chunks(l, n):
        c = -(-l.numel() // n); return [l[i * c:(i + 1) * c] for i in range(n)]
    v = {"C bkt32 (current)": [bucket_sort(c, 32, total) for l in lists for c in chunks(l, cpr)]}
    for nbk in (32, 64, 256):
        v[f"PA merged bkt{nbk}"] = pa(lists, N, nbk, total)
    v["PA seq-owner bkt256"] = pa(lists, N, 256, total, seq_owner=True)
    v["PA seq-owner bkt64"] = pa(lists, N, 64, total, seq_owner=True)
    run_set(batch, N, v, nbytes)
# batch 1 (decode1 full style): one request, N CTAs with equal chunks
lists, kc, vc, total = make(1, spread=False)
rows = sum(int(l.numel()) for l in lists); nbytes = rows * 256
for N in (224, 256):
    v = {}
    l = lists[0]; c = -(-l.numel() // N)
    ch = [l[i * c:(i + 1) * c] for i in range(N)]
    v["random"] = ch
    v["bkt32"] = [bucket_sort(x, 32, total) for x in ch]
    v["bkt256"] = [bucket_sort(x, 256, total) for x in ch]
    v["sorted"] = [x.sort().values for x in ch]
    s = l.sort().values
    v["interleave"] = [s[i::N] for i in range(N)]
    run_set(1, N, v, nbytes)
print("DONE")
