"""moeS debug probes: H1 (inter) vs reference per expert, one-hot inputs to reveal K / layout errors.
  flock /work/.gpu.lock python dev/moes/dbg.py [--T 16] [--onehot k0]"""
import argparse, math, os, sys, time, torch
HERE = os.path.dirname(os.path.abspath(__file__)); ROOT = os.path.dirname(os.path.dirname(HERE))
sys.path.insert(0, HERE); sys.path.insert(0, ROOT)
import nvfp4
from sibpack import _sib_repack
from gen import source, CPP
from torch.utils.cpp_extension import load_inline
ap = argparse.ArgumentParser()
ap.add_argument("--T", type=int, default=16)
ap.add_argument("--onehot", type=int, default=-1)
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--flags", default="")
args = ap.parse_args()
dev = "cuda"
bd = os.path.join(HERE, ".build"); os.makedirs(bd, exist_ok=True)
mod = load_inline("moes_test", cpp_sources=CPP, cuda_sources=source(), functions=["moes_maps", "moes_forward", "moes_reset"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"] + [f for f in args.flags.split() if f],
                  extra_ldflags=["-lcuda"], build_directory=bd, verbose=False)
E, HD, I = 32, 4096, 4096
gen = torch.Generator(device=dev).manual_seed(args.seed)
w13, w13sf, gs13, w2, w2sf, gs2 = [], [], [], [], [], []
for e in range(E):
    pk, sf, gs = nvfp4.random_weights(2 * I, HD, generator=gen, device=dev); w13.append(pk); w13sf.append(sf); gs13.append(float(gs))
    pk, sf, gs = nvfp4.random_weights(HD, I, generator=gen, device=dev); w2.append(pk); w2sf.append(sf); gs2.append(float(gs))
gs13 = torch.tensor(gs13, device=dev); gs2 = torch.tensor(gs2, device=dev)
ar8 = torch.arange(8, device=dev); mt1 = torch.arange(512, device=dev).view(512, 1)
rows13 = torch.cat([8 * mt1 + ar8, I + 8 * mt1 + ar8], dim=1)
rows2 = 16 * torch.arange(256, device=dev).view(256, 1) + torch.arange(16, device=dev)
mw1 = torch.empty((E, 512, 32, 1152), dtype=torch.uint8, device=dev); mw2 = torch.empty((E, 256, 32, 1152), dtype=torch.uint8, device=dev)
for e in range(E):
    mw1[e] = _sib_repack(w13[e], w13sf[e], rows13); mw2[e] = _sib_repack(w2[e], w2sf[e], rows2)
mw1 = mw1.view(E, 32, 16, 32, 1152).permute(0, 1, 3, 2, 4).contiguous()   # [e][unit16][granule][m-tile][1152]
mw2 = mw2.view(E, 16, 16, 32, 1152).permute(0, 1, 3, 2, 4).contiguous()
gs1k = (gs13 * 128.0).contiguous(); gs2k = (gs2 * 128.0).contiguous()
postw = torch.ones((HD,), device=dev)
LS = 64; ls = torch.tensor([LS], dtype=torch.int32, device=dev)
RMAX = 2560
xp = torch.zeros((RMAX, HD), dtype=torch.bfloat16, device=dev); h1 = torch.zeros((RMAX, HD), dtype=torch.bfloat16, device=dev)
z = torch.zeros((RMAX, HD), dtype=torch.bfloat16, device=dev); ss = torch.zeros((RMAX,), dtype=torch.float32, device=dev)
sched = torch.zeros((12288,), dtype=torch.int32, device=dev); ctrl = torch.zeros((512,), dtype=torch.int32, device=dev)
tmaps = torch.zeros((22 * 128,), dtype=torch.uint8, device=dev)
mod.moes_maps(tmaps, mw1, mw2, xp, h1)
mod.moes_reset(ctrl, 132)
T = args.T
g = torch.Generator(device=dev).manual_seed(7)
pn = (torch.randn((T, HD), generator=g, device=dev) * 0.5).to(torch.bfloat16)
if args.onehot >= 0:
    pn.zero_(); pn[:, args.onehot] = 1.0
# every token routes to local experts 0..7 (slot k -> expert k) for a clean per-expert check
ids = (LS + torch.arange(8, device=dev).view(1, 8).expand(T, 8)).contiguous().to(torch.int32)
wts = torch.full((T, 8), 1.0 / 8, device=dev)
out = torch.zeros((T, HD), dtype=torch.bfloat16, device=dev)
mod.moes_forward(pn, ids, wts, ls, mw1, mw2, gs1k, gs2k, postw, xp, h1, z, ss, sched, ctrl, tmaps, out, 132, 0)
torch.cuda.synchronize()
nv = int(sched[0]); print("nv", nv, "nu13", int(sched[1]), "nu2s", int(sched[2]), "nup", int(sched[3]), "rows", int(sched[4]))
ve = sched[16:16 + 8 * nv].view(nv, 8).tolist()
rt = sched[1024 + 4096 + 2048: 1024 + 4096 + 2048 + 2560]
# unpermute columns: packed col -> feature
o = torch.arange(64, device=dev)
s_, i_ = o // 16, o % 16
phys = 16 * ((i_ % 8) // 2) + 4 * s_ + 2 * (i_ // 8) + (i_ % 2)     # packed position o holds physical offset phys[o]
unperm = torch.empty(64, dtype=torch.long, device=dev); unperm[phys] = o   # feature f -> packed col
x = pn.float()
for v in range(min(nv, 3)):
    e, row0, np_, nreal = ve[v][0], ve[v][1], ve[v][2], ve[v][3]
    toks = rt[row0:row0 + nreal].long()
    W13 = nvfp4.dequantize(w13[e], w13sf[e], gs13[e])
    h = x[toks] @ W13.T
    inter_ref = torch.nn.functional.silu(h[:, :I]) * h[:, I:]
    hk = h1[row0:row0 + nreal].float()
    hk_un = hk.view(nreal, 64, 64)[:, :, unperm].reshape(nreal, HD)   # feature order
    err = (hk_un - inter_ref).norm() / inter_ref.norm()
    print(f"ve {v} e {e} rows {row0}+{nreal} Np {np_}: inter rel err {err:.3e}; |ref| {inter_ref.norm():.3e} |ours| {hk_un.norm():.3e}")
    # per 64-feature chunk error and which chunks match
    ce = ((hk_un - inter_ref).view(nreal, 64, 64).norm(dim=(0, 2)) / inter_ref.view(nreal, 64, 64).norm(dim=(0, 2)))
    print("   chunk errs:", [f"{c:.2f}" for c in ce[:8].tolist()], "... max", f"{ce.max():.2f}")
    # xp check: packed rows vs permuted pn
    xr = xp[row0:row0 + nreal].float().view(nreal, 64, 64)[:, :, unperm].reshape(nreal, HD)
    print(f"   xp rel err {(xr - x[toks]).norm() / x[toks].norm():.3e}")
    # per-token error
    te = (hk_un - inter_ref).norm(dim=1) / inter_ref.norm(dim=1)
    print("   token errs:", [f"{c:.2f}" for c in te.tolist()[:16]])
    # W2 check with the kernel's own inter (isolates W2 from W13)
    W2 = nvfp4.dequantize(w2[e], w2sf[e], gs2[e])
    y_ref = hk_un @ W2.T
    zk = z[row0:row0 + nreal].float()
    print(f"   z vs (ours inter @ W2) rel err {(zk - y_ref).norm() / y_ref.norm():.3e}; ss ref {y_ref.pow(2).sum(1)[:3].tolist()} ours(after combine zeroing) {ss[row0:row0+3].tolist()}")
    if args.onehot >= 0:
        k0 = args.onehot
        col = W13[:, k0]
        # which input column does our inter correspond to? compare hk_un (token 0) to silu(W13g[:, k]) * W13u[:, k] for all k in the chunk
        cand = torch.nn.functional.silu(W13[:I, :]) * W13[I:, :]     # [4096 features, 4096 k]
        d = (cand - hk_un[0].view(-1, 1)).norm(dim=0)
        kb = int(d.argmin())
        print(f"   one-hot k0 {k0}: best matching k {kb} (err {d[kb] / cand[:, kb].norm():.3e}); err at k0 {d[k0] / cand[:, k0].norm():.3e}")
