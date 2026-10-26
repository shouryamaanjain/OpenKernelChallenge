# rd deferred escapes (code bit 28): exactness (probe rows at escape columns) + graph timing vs the patched-in-loop codes
# usage: rddesc.py layer:m:MT,ST,WK,CS,D9 ...   (D9 without bit 28; each spec runs both)
import os, sys, statistics, torch, importlib.util, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v70.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
CPP = "void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);"
cfgs = [a.split(':') for a in sys.argv[1:]]
xl = []
for layer, m, c in cfgs:
    MT, ST, WK, CS, D9 = [int(v) for v in c.split(',')]
    KB = {"qkv_gate": 128, "pooler": 128, "o": 16, "unpooler": 64}[layer]
    kuc = KB // (CS * WK) if (D9 >> 5) & 1 else 0
    xl.append(f"RDX({MT}, {ST}, {WK}, {CS}, {kuc}, {D9 | (1 << 28)})")
HDR = "#define RD_XLIST " + " ".join(xl) + "\n"
ext = load_inline(os.environ.get("RDNAME", "rddesc1"), cpp_sources=CPP, cuda_sources=HDR + open('/work/muse_bf16_proj/src/rd.cu').read(), functions=["rd_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_SMALLM", "-DRD_ER4", "-DRD_ESR=16", "-DD9_LAYOUT", "-DRD_KUC"], verbose=False)


def plan_rd_def(S, KB, WK, CS, rows, cols, hb, lb, base, WR=1):
    """deferred escape records: [G * NW, 16, 2] int32: (n | row in strip << 8 | k in unit << 12, d bits << 16 | w bits)"""
    strip, kb = rows // 16, cols // 64
    kb0s = torch.tensor([(r * KB) // CS for r in range(CS + 1)])
    rank = torch.bucketize(kb, kb0s[1:], right=True)
    kb0 = kb0s[rank]
    KBc = kb0s[rank + 1] - kb0
    loc = kb - kb0
    w = torch.zeros_like(loc)
    for q in range(1, WK):
        w += (loc >= (q * KBc) // WK).long()
    n = loc - (w * KBc) // WK
    G, NW = (S // WR) * CS, WK * WR
    gid = ((strip // WR) * CS + rank) * NW + w * WR + strip % WR
    w0 = n | ((rows % 16) << 8) | ((cols % 64) << 12)
    wb = (hb << 8) | lb
    db = (((hb & 0x80) | base) << 8) | lb
    w1 = (db << 16) | wb
    order = torch.argsort(gid * 4096 + n)
    gid, w0, w1 = gid[order], w0[order], w1[order]
    counts = torch.bincount(gid, minlength=G * NW)
    assert int(counts.max()) <= 16, f"deferred escapes: {int(counts.max())} records in a warp"
    start = torch.zeros(G * NW + 1, dtype=torch.int64)
    start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    tab = torch.zeros((G * NW, 16, 2), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    tab[gid, pos, 0] = w0
    tab[gid, pos, 1] = w1
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()


W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=31):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
keep, cache = [], {}
for layer, m, c in cfgs:
    m = int(m); MT, ST, WK, CS, D9 = [int(v) for v in c.split(',')]
    w = W[layer]
    if layer == "unpooler" and m <= 8: w = w[:1024]
    n, k = w.shape
    if (layer, n) not in cache: cache[(layer, n)] = sub.compress_bf16(w.contiguous())
    comp = cache[(layer, n)]
    S, KB = n // 16, comp["KB"]
    rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
    x = ref.generate_input(m, layer, seed=7)["x"].clone()
    ecols = cols[:max(1, m // 2)].tolist()
    for i, cc in enumerate(ecols[:m]):
        if i % 2 == 0: x[i] = 0; x[i, cc] = 4.0     # probe rows at escape columns: outputs must equal the column exactly
    refo = x.double() @ w.double().t()
    prow = ((x != 0).sum(1) == 1).nonzero().flatten()
    WR = 1 << ((D9 >> 11) & 3); KU = KB // CS // WK
    ust = comp["units"][:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
    esc_std = sub.plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR)[:, :, 0][:, :16].contiguous().cuda()
    esc_def = plan_rd_def(S, KB, WK, CS, rows, cols, hb, lb, comp["base"], WR).cuda()
    gs, names = [], []
    for nm, code, esc in (("std", D9, esc_std), ("desc", D9 | (1 << 28), esc_def)):
        o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep += [o, esc, ust]
        f = lambda o=o, esc=esc, code=code: ext.rd_run(ust, x, o, esc, KB, comp["base"], MT, ST, WK, CS, 1, code)
        try:
            f(); torch.cuda.synchronize()
        except RuntimeError as e_:
            print("skip", nm, str(e_)[:120]); continue
        err = float((o.double() - refo).norm() / refo.norm())
        exact = bool(torch.equal(o[prow], refo[prow].to(torch.bfloat16))) if len(prow) else True
        names.append(f"{nm} err={err:.1e} exact={exact}"); gs.append(graph(f))
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        res = [tg(gs + [gfix]) for _ in range(3)]
    tf = statistics.median(r[-1] for r in res)
    print(f"{layer} m={m} rd({MT},{ST},{WK},{CS},{D9}) escapes={rows.numel()}: " + " | ".join(f"{nm} {statistics.median(r[i] for r in res) - tf:.2f}" for i, nm in enumerate(names)), flush=True)
