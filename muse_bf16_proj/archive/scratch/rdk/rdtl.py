# rd per-CTA timelines (RD_TL): which CTAs finish last, grouped by how many CTAs share their SM.
# usage: rdtl.py layer:m:MT,ST,WK,CS,D9 ...
import os, sys, statistics, torch, importlib.util, fcntl, collections
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v55.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
CPP = ("void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);\n"
       "torch::Tensor rd_tl_get(int64_t n);")
SRC = open('/work/muse_bf16_proj/src/rd.cu').read()
ext = load_inline("rdtl1", cpp_sources=CPP, cuda_sources=SRC, functions=["rd_run", "rd_tl_get"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_MORE", "-DRD_KUC", "-DRD_KUC_MORE", "-DRD_SMALLM", "-DRD_ER4", "-DD9_LAYOUT", "-DRD_TL"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
cache = {}
for spec_ in sys.argv[1:]:
    layer, m, cfg = spec_.split(':')
    m = int(m)
    w = W[layer]
    if layer == "unpooler" and m <= 8: w = w[:1024]
    n, k = w.shape
    if (layer, n) not in cache: cache[(layer, n)] = sub.compress_bf16(w.contiguous())
    comp = cache[(layer, n)]
    S, KB = n // 16, comp["KB"]
    rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
    x = ref.generate_input(m, layer, seed=7)["x"]
    MT, ST, WK, CS, D9 = [int(v) for v in cfg.split(',')]
    KU = KB // CS // WK
    WR = 1 << ((D9 >> 11) & 3)
    esc = sub.plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR)[:, :, 0].contiguous().cuda()
    ust = comp["units"][:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
    o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
    f = lambda: ext.rd_run(ust, x, o, esc, KB, comp["base"], MT, ST, WK, CS, 1, D9)
    f(); torch.cuda.synchronize()
    G = (S // WR) * CS
    runs = []
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        for rep in range(9):
            FL.sum(); torch.cuda.synchronize()
            f(); torch.cuda.synchronize()
            t = ext.rd_tl_get(G).view(G, 8).double()
            sm = t[:, 5].long()
            d = (t[:, :5] - t[:, 0].min()) / 1e3
            runs.append(d)
    d = torch.stack(runs).median(dim=0).values
    cnt = collections.Counter(sm.tolist())
    per = torch.tensor([cnt[int(s)] for s in sm])
    print(f"{layer} m={m} rd{(MT, ST, WK, CS, D9)} G={G} SMs used={len(cnt)} CTAs/SM hist={dict(collections.Counter(cnt.values()))}")
    for c in sorted(set(per.tolist())):
        sel = per == c
        def q(k):
            v = d[sel, k]
            return f"{float(v.min()):5.2f}/{float(v.median()):5.2f}/{float(v.max()):5.2f}"
        print(f"   SMs with {c} CTA(s): n={int(sel.sum())} start {q(0)} | first {q(1)} | loopend {q(2)} | red {q(3)} | end {q(4)}")
