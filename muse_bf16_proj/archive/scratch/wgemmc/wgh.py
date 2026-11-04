#!/usr/bin/env python3
"""Standalone wgemmc harness (local H100).

Extracts (read-only) the wgemmc kernel and its helpers from a layer submission file, optionally applies a variant
patch (python module with patch(cu: str) -> str), compiles it, checks exactness vs a fp32 reference, and times it
with CUDA-graph replays in three regimes:
  full   : N=4608 K=8192 (pooler+router), grid 132, weights rotated over 3 copies (cold, DRAM-bound on the H100)
  percta : N=3072 K=8192, grid 88 (same units per CTA as full; per-CTA DRAM share ~ H200's)
  l2     : N=1024 K=8192, grid 32 (12.7 MB, L2-resident: consumer/latency-bound per-CTA rate)
usage: wgh.py [--base FILE] [--variant mod.py] [--tag name] [--T 1,8] [--regimes full,percta,l2] [--prew-or 0x..]
"""
import argparse, importlib.util, os, sys, time
import torch
from torch.utils.cpp_extension import load_inline

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="/home/ubuntu/okc-work/muse_decode_layer/sub_final54.py")
ap.add_argument("--variant", default="")
ap.add_argument("--tag", default="base")
ap.add_argument("--T", default="1,8")
ap.add_argument("--regimes", default="full,percta,l2")
ap.add_argument("--prew-or", default="0")
ap.add_argument("--prew-and", default="0xffffffff")
ap.add_argument("--reps", type=int, default=200)
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--nocheck", action="store_true")
ap.add_argument("--trace", action="store_true")
ap.add_argument("--xe", action="store_true", help="pass the per-CTA escape table (XE builds)")
ap.add_argument("--pred", type=float, default=0.0, help="emulate a PDL predecessor that spins this many us then writes x")
args = ap.parse_args()

TXT = open(args.base).read()


def extract(txt):
    a0 = txt.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
    cu = txt[a0:txt.index('"""', a0)]

    def cut(s, a, b):
        i = s.index(a)
        return s[i:s.index(b, i)]
    A = cu[:cu.index("__global__ void boundary1_kernel")]
    B = cut(cu, "constexpr int BND_CTAS = 64;", "template <int TN, int S, bool ZM = false, int ZMU = 4>\n__global__")
    C = cut(cu, "static void make_map_rows", "template <int TN, int S, bool ZM = false, int ZMU = 4>\nstatic void wgemm_launch")
    D = cut(cu, "constexpr int CT_DATA = 12288", "void boundary1(torch::Tensor a")
    return A + "\nint g_lc_pending = 0;\n" + B + C + D


cu = extract(TXT)
# harness-only: launch grid override (the layer always launches 132)
assert cu.count("launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, xm3,") == 1
cu = cu.replace("launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, xm3,",
                "launch_pdl(k, dim3(g_wgh_grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, xm3,")
cu = cu.replace("constexpr int CT_DATA = 12288,", "static int g_wgh_grid = 132;\nvoid wgh_grid(int64_t g) { g_wgh_grid = (int)g; }\nconstexpr int CT_DATA = 12288,", 1)
cu += r"""
__global__ void wgh_pred_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, int n16, long long spin) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
long long t0 = clock64();
if (threadIdx.x == 0) { while (clock64() - t0 < spin) {} }
__syncthreads();
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
void wgh_pred(torch::Tensor src, torch::Tensor dst, double spin_us) {
int n16 = (int)(dst.numel() * dst.element_size() / 16);
wgh_pred_kernel<<<132, 128, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)src.data_ptr(), (uint4*)dst.data_ptr(), n16, (long long)(spin_us * 1830.0));
}
"""
if args.variant:
    spec = importlib.util.spec_from_file_location("variant", args.variant)
    vm = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(vm)
    cu = vm.patch(cu)
    # the dispatch in the layer: keep the harness grid override working on any new launch line
    cu = cu.replace("launch_pdl(k, dim3(132), dim3(320), sm,", "launch_pdl(k, dim3(g_wgh_grid), dim3(320), sm,")
CPP = ("void cdr_set(int64_t v);\nvoid wgh_grid(int64_t g);\nvoid wgh_pred(torch::Tensor src, torch::Tensor dst, double spin_us);\n" + ("torch::Tensor wgh_trc();\n" if args.trace else "") +
       "void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, "
       "int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig);\n")
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
t0 = time.time()
ext = load_inline("wgh_" + args.tag, cpp_sources=CPP, cuda_sources=cu, functions=["cdr_set", "wgh_grid", "wgemmc", "wgh_pred"] + (["wgh_trc"] if args.trace else []),
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
print(f"[{args.tag}] compiled in {time.time() - t0:.0f} s", flush=True)

# packer (exec'd from the layer file, unchanged)
a0 = TXT.index("CT_DATA = 12288\nCT_BYTES")
ns = {"torch": torch}
exec(TXT[a0:TXT.index("def _residual_coefficients", a0)], ns)
ct_compress = ns["_ct_compress"]

dev = torch.device("cuda")
torch.manual_seed(1234)
ext.cdr_set(5)  # layer: (_CDR=1 if tokens >= 1) | ((_UNPACE=2 & 3) << 1)


def prew_for(T):
    if T <= 8:   # layer: _PREW_E 8, _pc_field cap 4 + dec, _PSS 1, XFIRST, PER, XUP
        p = 8 | ((4 | 128) << 8) | (1 << 16) | (1 << 22) | (1 << 21) | (1 << 28)
    elif T <= 16:  # _PREW_E 8, cap 4 + dec, ssel (_PSS16 >> 2) & 3 = 0, XFIRST, PER
        p = 8 | ((4 | 128) << 8) | (0 << 16) | (1 << 22) | (1 << 21)
    else:  # _PREW 4, no cap, ssel _PSS16 & 3 = 2, XFIRST, PER
        p = 4 | (2 << 16) | (1 << 22) | (1 << 21)
    return (p & int(args.prew_and, 0)) | (int(args.prew_or, 0) if T <= 8 else int(os.environ.get("PREW_OR16", "0"), 0))


REG = {"full": (4608, 4096, 256, 132, 3), "percta": (3072, 3072, 256, 88, 3), "l2": (1024, 1024, 256, 32, 1),
       "l2s": (512, 512, 256, 32, 1), "l2l": (2048, 2048, 256, 32, 1), "pcs": (1536, 1536, 256, 88, 6), "pcl": (6144, 6144, 256, 88, 2),
       "pc44": (1536, 1536, 256, 44, 6), "pc66": (2304, 2304, 256, 66, 4), "pc110": (3840, 3840, 256, 110, 3), "pc22": (768, 768, 256, 22, 8),
       "unp": (8192, 8192, 256, 132, 3, 4096), "unp44": (2688, 2688, 256, 44, 3, 4096)}
res = {}
for reg in args.regimes.split(","):
    N, N0, N1, grid, ncopy = REG[reg][:5]
    K = REG[reg][5] if len(REG[reg]) > 5 else 8192
    ext.wgh_grid(grid)
    Ws, packs = [], []
    for c in range(ncopy):
        W = (torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16)
        tiles, eo, es = ct_compress(W)
        Ws.append(W)
        if args.xe and grid == 132:
            es = ns["_ct_esc_cta"](eo, es)
            assert es is not None
        packs.append((tiles, eo, es))
    nesc = int(packs[0][1][-1].item())
    for T in [int(t) for t in args.T.split(",")]:
        x = (torch.randn(T, K, device=dev)).to(torch.bfloat16)
        o0 = torch.zeros(T, N0, device=dev)
        o1 = torch.zeros(T, N1, device=dev)
        zb = torch.empty(0, device=dev)
        rs = torch.empty(0, device=dev, dtype=torch.int32)
        prew = prew_for(T)

        xsrc = x.clone()

        def call(c):
            o0.zero_(); o1.zero_()
            if args.pred > 0:
                ext.wgh_pred(xsrc, x, args.pred)
            ext.wgemmc(*packs[c], x, o0, o1, N, N0, N1, zb, prew, rs)
        if not args.nocheck:
            for c in range(ncopy):
                call(c)
                torch.cuda.synchronize()
                ref = x.float() @ Ws[c].float().t()
                r0 = ref[:, :N0]
                r1 = torch.zeros(T, N1, device=dev)
                if N > N0:
                    r1.index_add_(1, (torch.arange(N - N0, device=dev) % N1), ref[:, N0:])
                e0 = ((o0 - r0).norm() / r0.norm()).item()
                e1 = ((o1 - r1).norm() / max(r1.norm().item(), 1e-30)).item() if N > N0 else 0.0
                assert e0 < 1e-5 and e1 < 1e-5, (reg, T, c, e0, e1)
        # graph: rep x [zero, kernel] over rotating copies
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for c in range(ncopy):
                call(c)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        gz = torch.cuda.CUDAGraph()
        NPG = 12
        with torch.cuda.graph(g):
            for r in range(NPG):
                call(r % ncopy)
        with torch.cuda.graph(gz):
            for r in range(NPG):
                o0.zero_(); o1.zero_()
                if args.pred > 0:
                    ext.wgh_pred(xsrc, x, args.pred)
        ts, tz = [], []
        for rnd in range(args.rounds):
            for gg, acc in ((g, ts), (gz, tz)):
                gg.replay()
                torch.cuda.synchronize()
                e_s, e_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e_s.record()
                for _ in range(args.reps // NPG + 1):
                    gg.replay()
                e_e.record()
                torch.cuda.synchronize()
                acc.append(e_s.elapsed_time(e_e) * 1000 / ((args.reps // NPG + 1) * NPG))
        if args.trace:
            torch.cuda.synchronize()
            call((ncopy - 1) % ncopy) if ncopy > 1 else None
            torch.cuda.synchronize()
            for c in range(ncopy):
                call(c)
            torch.cuda.synchronize()
            tr = ext.wgh_trc().view(132, 64, 4).cpu()
            import statistics as st_
            U = N // 128 * (K // 64)
            rows = []
            for b in range(grid):
                t0_ = tr[b, 63, 0].item()
                nu = (U * (b + 1)) // grid - (U * b) // grid
                I = [tr[b, i, 0].item() - t0_ for i in range(min(nu, 63))]
                F = [tr[b, i, 1].item() - t0_ for i in range(min(nu, 63))]
                D = [tr[b, i, 2].item() - t0_ for i in range(min(nu, 63))]
                F4 = [tr[b, i, 3].item() - t0_ for i in range(min(nu, 63))]
                lat = [F[i] - I[i] for i in range(8, len(F))]
                dec = [D[i] - F[i] for i in range(len(F))]
                gap = [F[i + 1] - D[i] for i in range(len(F) - 1)]
                infl = []
                for i in range(len(F)):
                    infl.append(sum(1 for j in range(len(I)) if I[j] <= F[i] and (j >= i)))
                rows.append(dict(I0=I[0], F0=F[0], X=tr[b, 63, 1].item() - t0_, Flast=F[-1], E=tr[b, 63, 2].item() - t0_, E9=tr[b, 63, 3].item() - t0_,
                                 lat=st_.median(lat) if lat else 0, dec=st_.median(dec), gap=st_.median(gap), infl=st_.median(infl),
                                 iv=(F[-1] - F[8]) / max(1, len(F) - 9), w4=st_.median([F4[i] - F[i] for i in range(len(F))])))
            def md(k):
                v = sorted(r[k] for r in rows)
                return f"{k} {v[len(v)//2]:.0f} [{v[0]:.0f}..{v[-1]:.0f}]"
            print("   TRACE cyc: " + " | ".join(md(k) for k in ("I0", "F0", "X", "Flast", "E", "E9", "lat", "iv", "dec", "gap", "infl", "w4")), flush=True)
            fls = []
            for b in range(grid):
                t0_ = tr[b, 63, 0].item()
                s0, e0_, s1, e1_ = (tr[b, 62, k].item() for k in range(4))
                nu = (U * (b + 1)) // grid - (U * b) // grid
                if s0 > t0_ and e0_ > s0:
                    fls.append((b, nu, e0_ - s0, (e1_ - s1) if (s1 > t0_ and e1_ > s1) else -1, tr[b, 63, 2].item() - t0_))
            two = [f for f in fls if f[3] >= 0]; one = [f for f in fls if f[3] < 0]
            import statistics as st2
            if two: print(f"   FLUSH 2-seg CTAs {len(two)}: first(mid) flush med {st2.median(f[2] for f in two):.0f} max {max(f[2] for f in two):.0f} | last flush med {st2.median(f[3] for f in two):.0f} | end med {st2.median(f[4] for f in two):.0f}", flush=True)
            if one: print(f"   FLUSH 1-seg CTAs {len(one)}: flush med {st2.median(f[2] for f in one):.0f} max {max(f[2] for f in one):.0f} | end med {st2.median(f[4] for f in one):.0f}", flush=True)
        ts.sort(); tz.sort()
        t = ts[len(ts) // 2] - tz[len(tz) // 2]
        mb = N * K * 1.5 / 1e6 * 12416 / 12288
        res[(reg, T)] = t
        print(f"[{args.tag}] {reg:6s} T={T} N={N} grid={grid} esc={nesc} : {t:7.2f} us  (zero {tz[len(tz)//2]:.2f})  "
              f"{mb / t:6.2f} TB/s  {mb * 1e6 / t / grid / 1e3:6.1f} GB/s/CTA  spread {ts[-1] - ts[0]:.2f}", flush=True)
print("RESULT", args.tag, " ".join(f"{k[0]}:T{k[1]}={v:.2f}" for k, v in res.items()))
