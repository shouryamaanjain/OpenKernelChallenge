import torch, statistics, math, sys
sys.path.insert(0, "/work/muse_attention_decode/scratch")
from gbig_src import GBIG_SRC
from torch.utils.cpp_extension import load_inline
m = load_inline("gbig_t3", cpp_sources="void run(torch::Tensor pt, torch::Tensor kc, torch::Tensor vc, int64_t chunk, int64_t ctas_per_req, int64_t depth, int64_t occ, torch::Tensor sink);",
                cuda_sources=GBIG_SRC, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
dev = "cuda"
def make(batch, ctx=80000, seed=1, sort=False):
    g = torch.Generator(device=dev).manual_seed(seed)
    longest = math.ceil(ctx * 1.075)
    u = torch.rand((batch,), generator=g, device=dev)
    seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)
    max_pages = longest + 1
    total = batch * max_pages
    perm = torch.randperm(total, generator=g, device=dev).to(torch.int32)
    pt = torch.full((batch, max_pages), -1, dtype=torch.int32, device=dev)
    pp = (seq + 1).tolist(); off = 0
    for b in range(batch):
        pt[b, :pp[b]] = perm[off:off + pp[b]]; off += pp[b]
    kc = torch.randint(0, 120, (total, 128), dtype=torch.uint8, device=dev)
    vc = torch.randint(0, 120, (total, 128), dtype=torch.uint8, device=dev)
    return pt, kc, vc, sum(pp)
flush = torch.ones(96 << 20, dtype=torch.float32, device=dev)
sink = torch.zeros(4, device=dev)
def tm(fn, reps=15):
    ts = []
    for r in range(reps):
        flush.sum()
        a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
        a.record(); fn(); b.record(); torch.cuda.synchronize()
        ts.append(a.elapsed_time(b) * 1e3)
    return statistics.median(ts[2:])
for batch in (32, 16):
    pt, kc, vc, rows = make(batch)
    nbytes = rows * 256
    for srt in (False, True):
     if srt:
        L = pt.shape[1]
        for b in range(batch):   # sort each 1/8 chunk of the row by page index (what a per-CTA sort would give)
            ch = -(-L // 8)
            for c0 in range(0, L, ch):
                seg = pt[b, c0:c0 + ch]
                v = seg[seg >= 0].sort().values
                seg[:v.numel()] = v
     for cpr, depth, occ in ((8, 3, 2), (8, 2, 2), (4, 4, 1), (4, 6, 1), (16, 2, 2), (16, 3, 2)) if not srt else ((8, 3, 2), (8, 2, 2), (4, 4, 1)):
        chunk = -(-pt.shape[1] // cpr)
        t = tm(lambda: m.run(pt, kc, vc, chunk, cpr, depth, occ, sink))
        print(f"{'sorted ' if srt else ''}B={batch} ctas/req {cpr:2d} depth {depth} occ {occ}: {t:7.1f} us  {nbytes / t / 1e6:5.2f} TB/s ({nbytes / 1e6:.0f} MB)")
