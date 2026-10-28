# Proportional assignment (PA): each request gets n_b/D CTAs of capacity (fractional), CTAs straddling a request
# boundary get 2 owners; every CTA has exactly D rows -> equal address density -> lockstep sweeps.
import torch, statistics, math, sys
sys.path.insert(0, "/work/muse_attention_decode/scratch")
from gbig_src import GBIG_SRC
from torch.utils.cpp_extension import load_inline
m = load_inline("gbig_t3", cpp_sources="void run(torch::Tensor pt, torch::Tensor kc, torch::Tensor vc, int64_t chunk, int64_t ctas_per_req, int64_t depth, int64_t occ, torch::Tensor sink);",
                cuda_sources=GBIG_SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
dev = "cuda"
def make(batch, ctx=80000, seed=1):
    g = torch.Generator(device=dev).manual_seed(seed)
    longest = math.ceil(ctx * 1.075)
    u = torch.rand((batch,), generator=g, device=dev)
    seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)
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
def pa(lists, N, mode, total):
    R = sum(int(l.numel()) for l in lists); D = R / N
    per = [[] for _ in range(N)]
    C = 0.0
    for l in lists:
        n = l.numel(); k = n / D
        if mode == "golden":
            s = l.sort().values
            i = torch.arange(n, device=dev, dtype=torch.float64)
            y = C + k * torch.frac(i * 0.6180339887498949)
            src = s
        else:   # position chunks: contiguous positions of the request (random addresses)
            i = torch.arange(n, device=dev, dtype=torch.float64)
            y = C + k * (i + 0.5) / n
            src = l
        c = torch.clamp(y.floor().long(), 0, N - 1)
        for cc in torch.unique(c).tolist():
            per[cc].append(src[c == cc])
        C += k
    out = []
    for p in per:
        t = torch.cat(p) if p else torch.zeros(0, dtype=torch.int32, device=dev)
        if mode in ("golden", "chunk-sorted"): t = t.sort().values
        elif mode.startswith("chunk-bkt"): t = bucket_sort(t, int(mode[9:]), total)
        out.append(t)
    return out
for batch in (32, 16):
    lists, kc, vc, total = make(batch)
    rows = sum(int(l.numel()) for l in lists)
    nbytes = rows * 256
    N = 256; cpr = N // batch
    def chunks(l, n):
        c = -(-l.numel() // n); return [l[i * c:(i + 1) * c] for i in range(n)]
    variants = {}
    variants["A random"] = [c for l in lists for c in chunks(l, cpr)]
    variants["C bkt32"] = [bucket_sort(c, 32, total) for l in lists for c in chunks(l, cpr)]
    allr = torch.cat(lists).sort().values
    variants["E glob-interleave"] = [allr[i::N] for i in range(N)]
    for mode in ("golden", "chunk-sorted", "chunk-bkt1024", "chunk-bkt4096", "chunk-bkt256", "chunk-unsorted"):
        variants["PA " + mode] = pa(lists, N, mode, total)
    for name, pc in variants.items():
        pt, chunk = table(pc, cpr, batch)
        cn = [int(t.numel()) for t in pc]
        for depth in (3, 2):
            t = tm(lambda: m.run(pt, kc, vc, chunk, cpr, depth, 2, sink))
            print(f"B={batch} N {N} {name:20s} rows {min(cn)}..{max(cn)} depth {depth}: {t:7.1f} us  {nbytes / t / 1e6:5.2f} TB/s", flush=True)
print("DONE")
