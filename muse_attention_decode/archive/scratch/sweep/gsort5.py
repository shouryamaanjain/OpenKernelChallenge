# ALT2 (v240's assignment: single-owner segments cut at multiples of D and at request boundaries, N + B - 1 CTAs)
# vs PA (exactly D keys per CTA, 2-owner CTAs, seq-owner order) vs current.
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
    lists, kc, vc, total = make(batch)
    rows = sum(int(l.numel()) for l in lists); nbytes = rows * 256
    allc = torch.cat(lists)
    owner = torch.cat([torch.full((l.numel(),), b, device=dev) for b, l in enumerate(lists)])
    R = allc.numel()
    v = {}
    # current: 8 / 16 equal chunks per request (256 CTAs), bucket 32
    cpr = 256 // batch
    cur = []
    for l in lists:
        c = -(-l.numel() // cpr); cur += [bucket_sort(l[i * c:(i + 1) * c], 32, total) for i in range(cpr)]
    v["current (8|16 per req, bkt32)"] = cur
    for N in (264, 256):
        D = -(-R // N)
        v[f"PA N={N} seq-owner bkt256"] = [torch.cat([bucket_sort(allc[c*D:(c+1)*D][owner[c*D:(c+1)*D] == ob], 256, total) for ob in torch.unique(owner[c*D:(c+1)*D]).tolist()]) for c in range(N)]
    for nch in (264 - batch + 1, 256 - batch + 1):
        D = -(-R // nch)
        segs = []
        for c in range(nch):
            t = allc[c * D:(c + 1) * D]; o = owner[c * D:(c + 1) * D]
            for ob in torch.unique(o).tolist():
                segs.append(bucket_sort(t[o == ob], 256, total))
        v[f"ALT2 nchunk={nch} ({len(segs)} CTAs) bkt256"] = segs
    for name, pc in v.items():
        pt, chunk, n = flat_table(pc)
        for depth in (2,):
            t = tm(lambda: m.run(pt, kc, vc, chunk, n, depth, 2, sink))
            print(f"B={batch} {name:40s} depth {depth}: {t:7.1f} us  {nbytes / t / 1e6:5.2f} TB/s", flush=True)
print("DONE")
