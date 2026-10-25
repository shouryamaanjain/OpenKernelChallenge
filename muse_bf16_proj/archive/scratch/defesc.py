# deferred escapes in mk (AB=64): correctness + timing vs full (AB=0) and no-escape bound (AB=1), qkv m=32 cluster-3
import os, sys, statistics, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/scratch/v36abl.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
ext = sub._get_ext()
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')

def plan_mk_def(S, KB, SPC, CL, rows, cols, hb, lb, base, NW=16):
    """deferred escape records per (CTA, warp): word0 = global k, word1 = row in strip, word2 = fp32 bits of w - v"""
    KSTEP = 16 // SPC
    strip = rows // 16
    grp, s = strip // SPC, strip % SPC
    kb = cols // 64
    kp = ((kb + 1) * CL - 1) // KB
    kbl = kb - (kp * KB) // CL
    w = (kbl % KSTEP) * SPC + s
    cta = grp * CL + kp
    G = S // SPC * CL
    wbits = ((hb << 8) | lb).to(torch.int32)
    vbits = ((((hb >> 7) << 7) | base) << 8 | lb).to(torch.int32)
    wv = (wbits.to(torch.int16).view(torch.bfloat16)).float()
    vv = (vbits.to(torch.int16).view(torch.bfloat16)).float()
    delta = (wv.double() - vv.double()).float()
    gid = cta * NW + w
    order = torch.argsort(gid)
    gid, kk, rr, dd = gid[order], cols[order], (rows % 16)[order], delta[order]
    counts = torch.bincount(gid, minlength=G * NW)
    assert int(counts.max()) <= 32
    start = torch.zeros(G * NW + 1, dtype=torch.int64); start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    tab = torch.zeros((G * NW, 32, 4), dtype=torch.int64)
    tab[:, :, 0] = 0xFFFFFFFF
    tab[gid, pos, 0] = kk
    tab[gid, pos, 1] = rr
    tab[gid, pos, 2] = dd.view(torch.int32).to(torch.int64) & 0xFFFFFFFF
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous(), int(counts.max())

def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=51):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
layer, MT, SPC, CL = "qkv_gate", 32, 4, 3
comp = sub.compress_bf16(W[layer]); S, KB = comp["S"], comp["KB"]
rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
esc = sub.plan_mk(S, KB, SPC, CL, rows, cols, hb, lb).cuda()
escd, mx = plan_mk_def(S, KB, SPC, CL, rows, cols, hb, lb, comp["base"]); escd = escd.cuda()
print("max escapes per warp", mx, "total", rows.numel())
for m in (32, 20, 9):
    data = ref.generate_input(m, layer, seed=5 + m); x = data["x"]
    outs = {}
    for nm, e, abl in (("full", esc, 0), ("noesc", esc, 256 | (1 << 9)), ("deferred", escd, 256 | (64 << 9))):
        o = torch.empty((m, 2304), dtype=torch.bfloat16, device='cuda')
        ext.mk_run(comp["units"], x, o, e, KB, S, comp["base"], MT, SPC, CL, 3, comp["base"], 0, abl, nodbg); torch.cuda.synchronize()
        ok, msg = ref.check_implementation(data, o, W)
        print(f"m={m} {nm}: {'OK' if ok else 'BAD'} {msg[:100]}", flush=True)
x = torch.randn((32, 8192), device='cuda').to(torch.bfloat16); o = torch.empty((32, 2304), dtype=torch.bfloat16, device='cuda')
gs = [graph(lambda e=e, abl=abl: ext.mk_run(comp["units"], x, o, e, KB, S, comp["base"], MT, SPC, CL, 3, comp["base"], 0, abl, nodbg))
      for e, abl in ((esc, 0), (esc, 256 | (1 << 9)), (escd, 256 | (64 << 9)))] * 2
ts = tg(gs + [gfix])
print("timing full / noesc / deferred (x2): " + " | ".join(f"{t - ts[-1]:.2f}" for t in ts[:-1]))
