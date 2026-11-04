#!/usr/bin/env python3
"""H200 CHECK probe (bf16_proj submission, never scored): where do the T<=8 pooler+router XM wgemmc's ~4 us above the
DRAM floor go? Timing-only ablation twins of final56's XM instance (outputs wrong by design, never selectable):
  ABL 1 = consumers skip the x-landed wait | 2 = no flush / fl_last / drains | 4 = no escape loop | 8 = no HMMA
plus runtime prew variants (pre-PDL prefetch depth nw0, pcap, pdec) and XM2. Each config: 4 us PDL predecessor that
writes x, then the kernel; time beyond a predecessor-only graph. usage: mk_probe_xm.py OUT
"""
import sys

LAYER = "/home/ubuntu/okc-work/muse_decode_layer/sub_final56.py"
out = sys.argv[1]
TL = open(LAYER).read()


def grab(txt, name):
    key = name + ' = r"""'
    a = txt.index(key) + len(key)
    return txt[a:txt.index('"""', a)]


def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:90])
    return t.replace(a, b)


cu = grab(TL, "CUDA_SRC")


def cut(s, a, b):
    i = s.index(a)
    return s[i:s.index(b, i)]


A = cu[:cu.index("__global__ void boundary1_kernel")]
B = cut(cu, "constexpr int BND_CTAS = 64;", "template <int TN, int S, bool ZM = false, int ZMU = 4>\n__global__")
C = cut(cu, "static void make_map_rows", "template <int TN, int S, bool ZM = false, int ZMU = 4>\nstatic void wgemm_launch")
D = cut(cu, "constexpr int CT_DATA = 12288", "void boundary1(torch::Tensor a")
D = rep1(D, "template <int TN, int S, bool MS = false, bool XU = false, int XM = 0>\n__global__",
         "template <int TN, int S, bool MS = false, bool XU = false, int XM = 0, int ABL = 0>\n__global__")
D = rep1(D, "template <int TN, int S, bool MS = false, bool XU = false, int XM = 0>\nstatic void wgemmc_launch",
         "template <int TN, int S, bool MS = false, bool XU = false, int XM = 0, int ABL = 0>\nstatic void wgemmc_launch")
D = rep1(D, "auto k = wgemmc_kernel<TN, S, MS, XU, XM>;", "auto k = wgemmc_kernel<TN, S, MS, XU, XM, ABL>;")
# ablations
D = rep1(D, "} else if constexpr (XU) mbar_wait(smem_u32(xfb), 0);", "} else if constexpr (XU && !(ABL & 1)) mbar_wait(smem_u32(xfb), 0);")
D = rep1(D, "for (int e = e0 + lane; e < e1; e += 32) {", "for (int e = e0 + lane; e < ((ABL & 4) ? e0 : e1); e += 32) {")
D = rep1(D, "if (n1 > 0) fl_drain<TN>(fl, n1 - ((cdr_ && n2 == 0) ? 1 : 0), out0, out1, T, N0, N1, lane);",
         "if (n1 > 0 && !(ABL & 2)) fl_drain<TN>(fl, n1 - ((cdr_ && n2 == 0) ? 1 : 0), out0, out1, T, N0, N1, lane);")
D = rep1(D, "if (n2 > 0) fl_drain<TN>(fl, n2 - (cdr_ ? 1 : 0), out0, out1, T, N0, N1, lane, ~0ull, n1);",
         "if (n2 > 0 && !(ABL & 2)) fl_drain<TN>(fl, n2 - (cdr_ ? 1 : 0), out0, out1, T, N0, N1, lane, ~0ull, n1);")
D = rep1(D, "auto flush = [&](int rb) { if constexpr (XM) xm_sum(); fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };",
         "auto flush = [&](int rb) { if constexpr (XM) xm_sum(); if constexpr (!(ABL & 2)) fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); else { if (tid == 0 && d[0] == 1.2345f) out0[0] = d[1]; } };")
D = rep1(D, "if ((cdr & 1) && !rsig && u >= ub && ub == last_end) { if constexpr (XM) xm_sum(); fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1); }",
         "if ((cdr & 1) && !rsig && u >= ub && ub == last_end && !(ABL & 2)) { if constexpr (XM) xm_sum(); fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1); }")
D = rep1(D, "for (int k = 0; k < 4; k++) mma16816(dk[k], make_uint4(A[k][0], A[k][1], A[k][2], A[k][3]), q[2 * k], q[2 * k + 1]);",
         "for (int k = 0; k < 4; k++) { if constexpr (!(ABL & 8)) mma16816(dk[k], make_uint4(A[k][0], A[k][1], A[k][2], A[k][3]), q[2 * k], q[2 * k + 1]); "
         "else dk[k][0] += __uint_as_float((A[k][0] ^ A[k][1] ^ A[k][2] ^ A[k][3] ^ q[2 * k] ^ q[2 * k + 1]) & 0x3c000000u); }")
# dispatch: XM 1 with ABL from prew bits 24..27
old = "else if (xu_ && ((prew >> 29) & 1)) wgemmc_launch<8, 8, false, true, 1>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);"
new = ("else if (xu_ && ((prew >> 29) & 1)) {\nswitch ((prew >> 24) & 15) {\n"
       + "".join(f"case {a}: wgemmc_launch<8, 8, false, true, 1, {a}>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs); break;\n"
                 for a in (0, 1, 2, 4, 8, 7))
       + "default: TORCH_CHECK(false, \"abl\");\n}\n}")
D = rep1(D, old, new)
PRED = r"""
__global__ void h2p_pred_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, int n16, long long spin) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
long long t0 = clock64();
if (threadIdx.x == 0) { while (clock64() - t0 < spin) {} }
__syncthreads();
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
void h2p_pred(torch::Tensor src, torch::Tensor dst, double spin_us) {
int n16 = (int)(dst.numel() * dst.element_size() / 16);
h2p_pred_kernel<<<132, 128, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)src.data_ptr(), (uint4*)dst.data_ptr(), n16, (long long)(spin_us * 1830.0));
}
"""
wg_src = A + "\nint g_lc_pending = 0;\n" + B + C + D + PRED
wg_cpp = ("void cdr_set(int64_t v);\nvoid h2p_pred(torch::Tensor src, torch::Tensor dst, double spin_us);\n"
          "void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, "
          "int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig);\n")
a0 = TL.index("CT_DATA = 12288\nCT_BYTES")
ct_py = TL[a0:TL.index("def _residual_coefficients", a0)]
base = open("/home/ubuntu/okc-work/muse_bf16_proj/baseline.py").read()
probe = r'''

# ---------------------------------------------------------------------------------------------------------------------
# H200 diagnostics probe (CHECK only, never scored): T<=8 pooler+router XM wgemmc ablations, see mk_probe_xm.py
import os as _os, time as _time
_H2P_WG_SRC = ''' + repr(wg_src) + r'''
_H2P_WG_CPP = ''' + repr(wg_cpp) + r'''
_H2P_PY = ''' + repr(ct_py) + r'''


def _h2p():
    from torch.utils.cpp_extension import load_inline
    t0 = _time.time()
    _os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    wg = load_inline("h2p_wgxm_v1", cpp_sources=_H2P_WG_CPP, cuda_sources=_H2P_WG_SRC, functions=["cdr_set", "wgemmc", "h2p_pred"],
                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
    print(f"H2P compiled {_time.time() - t0:.0f}s", flush=True)
    ns = {"torch": torch, "os": _os}
    exec(_H2P_PY, ns)
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(99)
    wg.cdr_set(5)
    zb = torch.empty(0, device=dev)
    rs = torch.empty(0, device=dev, dtype=torch.int32)
    N, K, N0, N1 = 4608, 8192, 4096, 256
    Wp = [(torch.randn((N, K), generator=g, device=dev) / 90.5).to(torch.bfloat16) for _ in range(2)]
    ctp = [ns["_ct_compress"](W) for W in Wp]
    print(f"H2P packed {_time.time() - t0:.0f}s", flush=True)

    def bench(cfgs, rounds=7, npg=12, reps=8):
        graphs = {}
        s = torch.cuda.Stream()
        for name, call, nc in cfgs:
            s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                for c in range(nc): call(c)
            torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                for r in range(npg): call(r % nc)
            graphs[name] = gr
        tm = {k: [] for k in graphs}
        for r in range(rounds):
            for k, gr in graphs.items():
                gr.replay(); torch.cuda.synchronize()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record()
                for _ in range(reps): gr.replay()
                e1.record(); torch.cuda.synchronize()
                tm[k].append(e0.elapsed_time(e1) * 1000 / (reps * npg))
        return {k: sorted(v) for k, v in tm.items()}

    for T in (1, 8):
        x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16); xs = x.clone()
        o0 = torch.zeros((T, N0), device=dev); o1 = torch.zeros((T, N1), device=dev)
        base_p = 8 | ((4 | 128) << 8) | (1 << 16) | (1 << 22) | (1 << 21) | (1 << 28)

        def pc(prew):
            def f(c):
                o0.zero_(); o1.zero_()
                wg.h2p_pred(xs, x, 4.0)
                wg.wgemmc(*ctp[c], x, o0, o1, N, N0, N1, zb, prew, rs)
            return f

        def pz(c): o0.zero_(); o1.zero_(); wg.h2p_pred(xs, x, 4.0)
        xm = base_p | (1 << 29)
        cf = [("def", base_p), ("xm", xm), ("xm2", base_p | (1 << 30)),
              ("xm_noxw", xm | (1 << 24)), ("xm_notail", xm | (2 << 24)), ("xm_noesc", xm | (4 << 24)), ("xm_nomma", xm | (8 << 24)),
              ("xm_abl7", xm | (7 << 24)),
              ("xm_nw0", (xm & ~0xff) | 0), ("xm_nw4", (xm & ~0xff) | 4), ("xm_cap8", (xm & ~(0x7f << 8)) | (8 << 8)),
              ("xm_pdec0", xm & ~(1 << 15)), ("xm_cap0", (xm & ~(0xff << 8)))]
        for name, pw in cf[:2]:
            pc(pw)(1); torch.cuda.synchronize()
            ref = x.float() @ Wp[1].float().t()
            r1 = torch.zeros((T, N1), device=dev); r1.index_add_(1, torch.arange(N - N0, device=dev) % N1, ref[:, N0:])
            e = max(((o0 - ref[:, :N0]).norm() / ref[:, :N0].norm()).item(), ((o1 - r1).norm() / r1.norm()).item())
            print(f"H2P xm T={T} {name} relerr {e:.1e}", flush=True)
        cfgs = [(n, pc(pw), 2) for n, pw in cf] + [("pz", pz, 2)]
        tm = bench(cfgs)
        bz = tm["pz"][len(tm["pz"]) // 2]
        for n, _ in cf:
            a = tm[n]
            print(f"H2P xm T={T} {n:10s} {a[len(a) // 2] - bz:6.2f} us  [{a[0] - bz:.2f}..{a[-1] - bz:.2f}]", flush=True)
    print(f"H2P done {_time.time() - t0:.0f}s", flush=True)
'''
new_prep = '''def prepare(weights):
    try:
        _h2p()
    except Exception as e:
        print("H2P ERROR", repr(e)[:400], flush=True)
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
'''
s = base.replace("def prepare(weights):\n", new_prep, 1)
s = "# okc: problem=muse_bf16_proj\n" + s + probe
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()))
