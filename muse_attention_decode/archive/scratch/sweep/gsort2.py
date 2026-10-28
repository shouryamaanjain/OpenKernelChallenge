# H(nr, ng): CTA (r, g) gets rows owned by request group g that fall in address range r, sorted by address.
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
for batch in (32, 16):
    lists, kc, vc, total = make(batch)
    rows = sum(int(l.numel()) for l in lists)
    nbytes = rows * 256
    N = 256 if batch == 32 else 128
    cpr = N // batch
    for ng in (batch, batch // 2, batch // 4, batch // 8, 1):
        nr = N // ng
        gs = batch // ng
        per = []
        for g in range(ng):
            allg = torch.cat(lists[g * gs:(g + 1) * gs]).sort().values
            # equal-count ranges within this group would break lockstep across groups; use fixed address ranges
            edges = [total * r // nr for r in range(nr + 1)]
            for r in range(nr):
                sel = allg[(allg >= edges[r]) & (allg < edges[r + 1])]
                per.append(sel)
        cnts = [int(t.numel()) for t in per]
        pt, chunk = table(per, cpr, batch)
        for depth, occ in ((3, 2),):
            t = tm(lambda: m.run(pt, kc, vc, chunk, cpr, depth, occ, sink))
            print(f"B={batch} H(nr={nr:3d}, ng={ng:2d}) owners/CTA {gs:2d} rows/CTA {min(cnts)}..{max(cnts)} depth {depth}: {t:7.1f} us  {nbytes / t / 1e6:5.2f} TB/s", flush=True)
    # equal-count variant of 1-owner ranges: CTA q of request b takes the q-th equal-count slice of b's sorted list
    per = []
    for b in range(batch):
        s = lists[b].sort().values; c = -(-s.numel() // cpr)
        per += [s[q * c:(q + 1) * c] for q in range(cpr)]
    pt, chunk = table(per, cpr, batch)
    t = tm(lambda: m.run(pt, kc, vc, chunk, cpr, 3, 2, sink))
    print(f"B={batch} equal-count sorted slices (1 owner): {t:7.1f} us  {nbytes / t / 1e6:5.2f} TB/s", flush=True)
print("DONE")
