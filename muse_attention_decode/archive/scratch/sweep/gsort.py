# DRAM ordering study: same random K/V row gather (gbig kernel), different assignments of rows to CTAs.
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
    # per_cta: list over CTAs (b-major: cta = b*cpr + q) of int32 tensors; pad each to a common chunk with -1 -> row 0? use repeat of last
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
    key = (t >> sh).long()
    order = torch.sort(key, stable=True).indices
    return t[order]
for batch in (32, 16):
    lists, kc, vc, total = make(batch)
    rows = sum(int(l.numel()) for l in lists)
    nbytes = rows * 256
    for cpr in (8,):
        variants = {}
        # A: original, contiguous chunks per CTA
        def chunks(l, n):
            c = -(-l.numel() // n); return [l[i * c:(i + 1) * c] for i in range(n)]
        variants["A random"] = [c for l in lists for c in chunks(l, cpr)]
        variants["C bkt32"] = [bucket_sort(c, 32, total) for l in lists for c in chunks(l, cpr)]
        variants["G bkt1024"] = [bucket_sort(c, 1024, total) for l in lists for c in chunks(l, cpr)]
        variants["B sorted"] = [c.sort().values for l in lists for c in chunks(l, cpr)]
        variants["D req-interleave"] = [l.sort().values[q::cpr] for l in lists for q in range(cpr)]
        allr = torch.cat(lists).sort().values
        N = batch * cpr
        variants["E glob-interleave"] = [allr[i::N] for i in range(N)]
        c = -(-allr.numel() // N)
        variants["F glob-contig"] = [allr[i * c:(i + 1) * c] for i in range(N)]
        for name, pc in variants.items():
            pt, chunk = table(pc, cpr, batch)
            for depth, occ in ((3, 2), (2, 2)):
                t = tm(lambda: m.run(pt, kc, vc, chunk, cpr, depth, occ, sink))
                print(f"B={batch} cpr {cpr} {name:18s} depth {depth} occ {occ}: {t:7.1f} us  {nbytes / t / 1e6:5.2f} TB/s", flush=True)
print("DONE")
