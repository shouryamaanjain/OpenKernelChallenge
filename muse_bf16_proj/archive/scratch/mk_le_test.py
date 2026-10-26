# mk with linked per-lane escapes (abl 1024) vs the warp-loop escapes: correctness + cold-L2 graph timing
import os, sys, statistics, torch, importlib.util, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v40.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ext = load_inline("mkle1", cpp_sources="void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base, int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router, int64_t abl, torch::Tensor dbg);",
                  cuda_sources=open('/work/muse_bf16_proj/src/mk.cu').read(), functions=["mk_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-DMK_MORE"], extra_ldflags=["-lcuda"], verbose=False)

def records_linked(cta, w, n, rows, cols, hb, G, NW, lane_elem):
    lane, elem = lane_elem(rows, cols)
    lane, elem, n, hb = lane.long(), elem.long(), n.long(), hb.long()
    gid = (cta * NW + w).long()
    order = torch.argsort(gid * (1 << 20) + n * 32 + lane)
    gid, n, lane, elem, hb = gid[order], n[order], lane[order], elem[order], hb[order]
    counts = torch.bincount(gid, minlength=G * NW)
    assert int(counts.max()) <= 32, f"too many escapes for one warp: {int(counts.max())}"
    assert int(n.max()) < 255
    start = torch.zeros(G * NW + 1, dtype=torch.int64); start[1:] = torch.cumsum(counts, 0)
    pos = torch.arange(gid.numel()) - start[gid]
    o2 = torch.argsort((gid * 32 + lane) * 64 + pos)
    nxt = torch.full_like(pos, 63)
    same = (gid[o2][1:] == gid[o2][:-1]) & (lane[o2][1:] == lane[o2][:-1])
    ns = torch.full_like(pos, 63); ns[:-1] = torch.where(same, pos[o2][1:], torch.full_like(pos[o2][1:], 63)); nxt[o2] = ns
    rec = n | (lane << 8) | (elem << 13) | (hb << 18) | (nxt << 26)
    tab = torch.zeros((G * NW, 128), dtype=torch.int64)
    tab[:, :32] = 0xFFFFFFFF
    tab[gid, pos] = rec
    firstpos = torch.full((G * NW * 32,), 255, dtype=torch.int64).scatter_reduce(0, gid * 32 + lane, pos, reduce="amin")
    fb = firstpos.view(G * NW, 8, 4)
    tab[:, 32:40] = fb[:, :, 0] | (fb[:, :, 1] << 8) | (fb[:, :, 2] << 16) | (fb[:, :, 3] << 24)
    return torch.where(tab >= 2**31, tab - 2**32, tab).to(torch.int32).contiguous()

def plan_mk_linked(S, KB, SPC, CL, rows, cols, hb):
    KSTEP = 16 // SPC
    strip = rows // 16
    grp, s = strip // SPC, strip % SPC
    kb = cols // 64
    kp = ((kb + 1) * CL - 1) // KB
    kbl = kb - (kp * KB) // CL
    w, n = (kbl % KSTEP) * SPC + s, kbl // KSTEP
    return records_linked(grp * CL + kp, w, n, rows, cols, hb, S // SPC * CL, 16, sub.perm_lane_elem)

W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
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
keep = []
for spec_ in sys.argv[1:]:
    layer, m, MT, SPC, CL, R = spec_.split(':'); m, MT, SPC, CL, R = int(m), int(MT), int(SPC), int(CL), int(R)
    w = W[layer].contiguous(); n, K = w.shape
    cb = sub.compress_bf16(w)
    S, KB = cb["S"], cb["KB"]
    rows, cols, hb, lb = cb["rows"].cpu(), cb["cols"].cpu(), cb["hb"].cpu(), cb["lb"].cpu()
    esc_old = sub.plan_mk(S, KB, SPC, CL, rows, cols, hb, lb).cuda()
    esc_new = plan_mk_linked(S, KB, SPC, CL, rows, cols, hb).cuda()
    torch.manual_seed(0)
    x = torch.randn((m, K), device='cuda').to(torch.bfloat16); x[::8] = 0; x[::8, 5] = 2.0
    refo = x.double() @ w.double().t()
    res = []
    for nm, esc, abl in (("old", esc_old, 0), ("linked", esc_new, 1024)):
        o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep += [o, esc]
        f = (lambda o=o, esc=esc, abl=abl: ext.mk_run(cb["units"], x, o, esc, KB, S, cb["base"], MT, SPC, CL, R, cb["base"], 0, abl, nodbg))
        f(); torch.cuda.synchronize()
        err = float((o.double() - refo).norm() / refo.norm()); pe = float((o[::8].double() - refo[::8]).abs().max())
        res.append((nm, f, err, pe))
    with open('/work/.gpu.lock', 'w') as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        ts = tg([graph(r[1]) for r in res] + [gfix])
    print(f"{layer} m={m} mk{(MT, SPC, CL, R)}: " + " | ".join(f"{r[0]} t={t - ts[-1]:.2f} err={r[2]:.1e} probe={r[3]:.1e}" for r, t in zip(res, ts[:-1])), flush=True)
