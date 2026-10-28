# Calibration: the real current kernel's assignment (fixed chunks of ceil(max_pages / cpr) positions, last chunk of a
# request partial, bucket 32) vs PA (exactly D keys per CTA, seq-owner).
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
    return lists, kc, vc, total, max_pages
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
def flat_table(per_cta):
    n = len(per_cta)
    chunk = max(int(t.numel()) for t in per_cta)
    chunk = (chunk + 63) // 64 * 64
    pt = torch.full((1, n * chunk), -1, dtype=torch.int32, device=dev)
    for i, t in enumerate(per_cta):
        pt[0, i * chunk: i * chunk + t.numel()] = t
    return pt, chunk, n
def bucket_sort(t, nbk, total):
    sh = 0
    while (total >> sh) >= nbk: sh += 1
    return t[torch.sort((t >> sh).long(), stable=True).indices]
for batch in (32, 16):
    lists, kc, vc, total, max_pages = make(batch)
    rows = sum(int(l.numel()) for l in lists); nbytes = rows * 256
    allc = torch.cat(lists)
    owner = torch.cat([torch.full((l.numel(),), b, device=dev) for b, l in enumerate(lists)])
    R = allc.numel()
    v = {}
    cpr = 256 // batch
    ch = -(-max_pages // cpr)
    v["real current (fixed chunks, bkt32)"] = [bucket_sort(l[i * ch:(i + 1) * ch], 32, total) for l in lists for i in range(cpr)]
    v["real current, bkt256"] = [bucket_sort(l[i * ch:(i + 1) * ch], 256, total) for l in lists for i in range(cpr)]
    for N in (264, 256):
        D = -(-R // N)
        v[f"PA N={N} seq-owner bkt256"] = [torch.cat([bucket_sort(allc[c*D:(c+1)*D][owner[c*D:(c+1)*D] == ob], 256, total) for ob in torch.unique(owner[c*D:(c+1)*D]).tolist()]) for c in range(N)]
        v[f"PA N={N} seq-owner bkt32"] = [torch.cat([bucket_sort(allc[c*D:(c+1)*D][owner[c*D:(c+1)*D] == ob], 32, total) for ob in torch.unique(owner[c*D:(c+1)*D]).tolist()]) for c in range(N)]
    for name, pc in v.items():
        pt, chunk, n = flat_table(pc)
        res = []
        for depth in (2, 3):
            t = tm(lambda: m.run(pt, kc, vc, chunk, n, depth, 2, sink))
            res.append(f"d{depth} {t:6.1f} us {nbytes / t / 1e6:4.2f}")
        print(f"B={batch} {name:36s} " + "  ".join(res), flush=True)
print("DONE")
