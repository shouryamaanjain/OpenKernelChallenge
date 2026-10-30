"""moeS standalone test + benchmark (run inside the container under the GPU lock):
  flock /work/.gpu.lock python dev/moes/test.py [--shapes 16,32,128,256] [--bench] [--seed 1]"""
import argparse, math, os, sys, time, torch
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import nvfp4
from sibpack import _sib_repack
from gen import source, CPP
from torch.utils.cpp_extension import load_inline

ap = argparse.ArgumentParser()
ap.add_argument("--shapes", default="16,32,128,256")
ap.add_argument("--bench", action="store_true")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--skew", type=float, default=0.3, help="local expert weight decay per rank (higher = more skew)")
ap.add_argument("--local_mass", type=float, default=0.2, help="share of the routing mass on this GPU's 32 experts (judge-like ~0.2)")
ap.add_argument("--grid", type=int, default=132)
ap.add_argument("--reps", type=int, default=10)
ap.add_argument("--flags", default="")
ap.add_argument("--nopdl", action="store_true")
ap.add_argument("--noflush", action="store_true")
args = ap.parse_args()

dev = "cuda"
bd = os.path.join(HERE, ".build")
os.makedirs(bd, exist_ok=True)
t0 = time.time()
import hashlib
bn = "moes_test_" + hashlib.md5(args.flags.encode()).hexdigest()[:6]
bd = os.path.join(HERE, ".build_" + bn)
os.makedirs(bd, exist_ok=True)
mod = load_inline(bn, cpp_sources=CPP, cuda_sources=source(), functions=["moes_maps", "moes_forward", "moes_trace", "moes_reset"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo", "-Xptxas", "-v"] + ([f for f in args.flags.split() if f]),
                  extra_ldflags=["-lcuda"], build_directory=bd, verbose=("PTXV" in os.environ))
dbg = torch.zeros((args.grid * 8 + 8,), dtype=torch.int64, device=dev)
mod.moes_trace(dbg)
print(f"compiled in {time.time() - t0:.0f} s")

E, HD, I = 32, 4096, 4096
gen = torch.Generator(device=dev).manual_seed(args.seed)
w13, w13sf, gs13, w2, w2sf, gs2 = [], [], [], [], [], []
for e in range(E):
    pk, sf, gs = nvfp4.random_weights(2 * I, HD, generator=gen, device=dev)
    w13.append(pk); w13sf.append(sf); gs13.append(gs * math.exp(0.3 * torch.randn((), generator=gen, device=dev).item()))
    pk, sf, gs = nvfp4.random_weights(HD, I, generator=gen, device=dev)
    w2.append(pk); w2sf.append(sf); gs2.append(gs * math.exp(0.3 * torch.randn((), generator=gen, device=dev).item()))
gs13 = torch.tensor([float(g) for g in gs13], device=dev); gs2 = torch.tensor([float(g) for g in gs2], device=dev)
ar8 = torch.arange(8, device=dev)
mt1 = torch.arange(512, device=dev).view(512, 1)
rows13 = torch.cat([8 * mt1 + ar8, I + 8 * mt1 + ar8], dim=1)
rows2 = 16 * torch.arange(256, device=dev).view(256, 1) + torch.arange(16, device=dev)
mw1 = torch.empty((E, 512, 32, 1152), dtype=torch.uint8, device=dev)
mw2 = torch.empty((E, 256, 32, 1152), dtype=torch.uint8, device=dev)
for e in range(E):
    mw1[e] = _sib_repack(w13[e], w13sf[e], rows13)
    mw2[e] = _sib_repack(w2[e], w2sf[e], rows2)
mw1 = mw1.view(E, 32, 16, 32, 1152).permute(0, 1, 3, 2, 4).contiguous()   # [e][unit16][granule][m-tile][1152]
mw2 = mw2.view(E, 16, 16, 32, 1152).permute(0, 1, 3, 2, 4).contiguous()
gs1k = (gs13 * 128.0).contiguous(); gs2k = (gs2 * 128.0).contiguous()
postw = (1.0 + 0.1 * torch.randn((HD,), generator=gen, device=dev)).contiguous()
LS = 64   # local_start: this GPU's experts are global ids 64..95
ls = torch.tensor([LS], dtype=torch.int32, device=dev)
RMAX = 2560
xp = torch.zeros((RMAX, HD), dtype=torch.bfloat16, device=dev)
h1 = torch.zeros((RMAX, HD), dtype=torch.bfloat16, device=dev)
z = torch.zeros((RMAX, HD), dtype=torch.bfloat16, device=dev)
ss = torch.zeros((RMAX,), dtype=torch.float32, device=dev)
sched = torch.zeros((12288,), dtype=torch.int32, device=dev)
ctrl = torch.zeros((512,), dtype=torch.int32, device=dev)
tmaps = torch.zeros((22 * 128,), dtype=torch.uint8, device=dev)
mod.moes_maps(tmaps, mw1, mw2, xp, h1)
mod.moes_reset(ctrl, 132)
flush = torch.empty((256 << 20,), dtype=torch.uint8, device=dev)


def make_case(T, seed):
    g = torch.Generator(device=dev).manual_seed(seed)
    pn = (torch.randn((T, HD), generator=g, device=dev) * 0.5).to(torch.bfloat16)
    # skewed routing: local experts get rank-decaying weights, remote experts a small uniform weight
    rank = torch.randperm(E, generator=g, device=dev).float()
    wl = torch.exp(-args.skew * rank)
    probs = torch.full((256,), (1.0 - args.local_mass) / 224, device=dev)
    probs[LS:LS + E] = wl / wl.sum() * args.local_mass
    ids = torch.multinomial(probs.expand(T, -1), 8, replacement=False, generator=g).to(torch.int32)
    sc = torch.rand((T, 8), generator=g, device=dev) + 0.1
    wts = (sc / sc.sum(-1, keepdim=True)).contiguous()
    return pn, ids, wts


def reference(pn, ids, wts):
    T = pn.shape[0]
    x = pn.float()
    out = torch.zeros((T, HD), dtype=torch.float32, device=dev)
    local = (ids.long() - LS) % 256
    for e in torch.unique(local).tolist():
        if not 0 <= e < E:
            continue
        tok, slot = (local == e).nonzero(as_tuple=True)
        W13 = nvfp4.dequantize(w13[e], w13sf[e], gs13[e])
        W2 = nvfp4.dequantize(w2[e], w2sf[e], gs2[e])
        h = x[tok] @ W13.T
        inter = torch.nn.functional.silu(h[:, :I]) * h[:, I:]
        y = (inter @ W2.T) * postw
        y = y * torch.rsqrt(y.pow(2).mean(-1, keepdim=True) + 1e-8)
        out.index_add_(0, tok, y * wts[tok, slot, None])
    return out


def run(pn, ids, wts, out):
    mod.moes_forward(pn, ids, wts, ls, mw1, mw2, gs1k, gs2k, postw, xp, h1, z, ss, sched, ctrl, tmaps, out, args.grid, 2 if args.nopdl else 0)


for T in [int(x) for x in args.shapes.split(",")]:
    pn, ids, wts = make_case(T, args.seed * 1000 + T)
    out = torch.zeros((T, HD), dtype=torch.bfloat16, device=dev)
    local = (ids.long() - LS) % 256
    cnts = torch.bincount(local[local < E], minlength=E)
    active = int((cnts > 0).sum())
    routes = int(cnts.sum())
    groups = int(((cnts[cnts > 0] + 63) // 64).sum())
    mb = groups * (8192 * 4096 + 4096 * 4096) * 0.5625 / 1e6
    run(pn, ids, wts, out)
    torch.cuda.synchronize()
    ref = reference(pn, ids, wts)
    o = out.float()
    err = (o - ref).norm() / ref.norm()
    rowerr = ((o - ref).norm(dim=1) / ref.norm(dim=1).clamp(min=1e-6)).max()
    nan = int(torch.isnan(o).sum())
    print(f"T={T:4d} experts {active:2d} (groups {groups}) routes {routes:4d} tokens/expert {sorted(cnts.tolist(), reverse=True)[:12]} | rel L2 {err:.3e} worst row {rowerr:.3e} nan {nan} | {mb:.0f} MB")
    if nan or err > 1e-2:
        print("  sched:", sched[:6].tolist())
        print("  ctrl cnt13:", ctrl[:8].tolist(), "rows:", ctrl[64:72].tolist(), "pool:", int(ctrl[128]))
    # second call: state reset check (ss zero at rest)
    out2 = torch.zeros_like(out)
    run(pn, ids, wts, out2)
    torch.cuda.synchronize()
    d2 = (out2.float() - o).abs().max().item()
    print(f"      second call max |diff| {d2:.2e}  ss max {ss.abs().max().item():.2e}")
    if "MS_WD" in args.flags:
        print("      watchdog hits (loop id: count):", {i: int(v) for i, v in enumerate(ctrl[300:312].tolist()) if v})
    if args.bench:
        g = torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        with torch.cuda.stream(s):
            run(pn, ids, wts, out)
            torch.cuda.synchronize()
            with torch.cuda.graph(g, stream=s):
                run(pn, ids, wts, out)
        torch.cuda.synchronize()
        ts = []
        te = []
        for _ in range(3):   # eager calls, timed the same way
            if not args.noflush: flush.fill_(1)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); run(pn, ids, wts, out); e1.record(); torch.cuda.synchronize()
            te.append(e0.elapsed_time(e1) * 1e3)
        print(f"      eager calls: {[round(x, 1) for x in te]} us")
        for _ in range(args.reps):
            if not args.noflush: flush.fill_(1)
            torch.cuda.synchronize()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); g.replay(); e1.record(); torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
        ts.sort()
        t = ts[len(ts) // 2]
        print(f"      graph replay {t:7.1f} us (min {ts[0]:.1f})  {mb / t:.2f} TB/s over the active experts' bytes")
        if "MS_WD" in args.flags:
            print("      watchdog hits after bench (loop id: count):", {i: int(v) for i, v in enumerate(ctrl[300:312].tolist()) if v}, "stuck unit/stage/ready/cta:", ctrl[320:324].tolist())
        if "MS_TRACE" in args.flags:
            dd = dbg.double().cpu()
            d = dd[:args.grid * 8].view(args.grid, 8)
            t0 = d[:, 0].min()
            ex = (dd[args.grid * 8:args.grid * 8 + 4] - t0) / 1e3
            rel = (d - t0) / 1e3
            def st(i):
                v = rel[:, i]; return f"{v.min():6.1f}/{v.median():6.1f}/{v.max():6.1f}"
            print(f"      stamps (min/med/max us after first entry): entry {st(0)} | sched {st(1)} | first TMA {st(2)} | rows packed {st(5)} | producer end {st(3)} | consumer end {st(4)}")
            if "MS_TRACE2" in args.flags:
                raw = dbg[:args.grid * 8].view(args.grid, 8)
                un = (raw[:, 6] >> 48).double(); stg = (raw[:, 6] & ((1 << 48) - 1)).double() / 1e3; epi = raw[:, 7].double() / 1e3
                print(f"      per CTA: units med {un.median():.0f}, stage-loop time med {stg.median():.1f} us ({(stg / un.clamp(min=1)).median():.2f} per unit), epilogue med {epi.median():.1f} us ({(epi / un.clamp(min=1)).median():.2f} per unit)")
