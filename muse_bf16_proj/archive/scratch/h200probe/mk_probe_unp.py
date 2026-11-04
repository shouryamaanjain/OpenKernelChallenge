#!/usr/bin/env python3
"""Build an H200 CHECK probe (bf16_proj submission, never scored): baseline kernel_fn + a prepare-time timing probe of
the decode layer's T 8..32 pooler/unpooler kernels, built from the layer files (read-only), all on the real H200:
  unpooler (8192 x 4096) T=16/32: wq (layer config 32,16,8) | wq xs 16 | wgemmc MS (layer fallback) | wgemmc XN-L
  pooler (4608 x 8192) T=16/32: wgemmc default | XN-L ; T=8: XU default | XM (calibration vs the in-layer A/B)
Each config: 4 us PDL predecessor that writes x, then the kernel; time beyond a predecessor-only graph (interleaved
rounds, medians). Diagnostics only.  usage: mk_probe_unp.py OUT
"""
import sys

LAYER = "/home/ubuntu/okc-work/muse_decode_layer/sub_final55.py"
XNL = "/home/ubuntu/okc-work/muse_bf16_proj/scratch/wgemmc/sub_xn55L.py"
out = sys.argv[1]
TL = open(LAYER).read()
TX = open(XNL).read()


def grab(txt, name, raw=True):
    key = name + (' = r"""' if raw else ' = """')
    a = txt.index(key) + len(key)
    return txt[a:txt.index('"""', a)]


def extract_wg(txt):
    cu = grab(txt, "CUDA_SRC")

    def cut(s, a, b):
        i = s.index(a)
        return s[i:s.index(b, i)]
    A = cu[:cu.index("__global__ void boundary1_kernel")]
    B = cut(cu, "constexpr int BND_CTAS = 64;", "template <int TN, int S, bool ZM = false, int ZMU = 4>\n__global__")
    C = cut(cu, "static void make_map_rows", "template <int TN, int S, bool ZM = false, int ZMU = 4>\nstatic void wgemm_launch")
    D = cut(cu, "constexpr int CT_DATA = 12288", "void boundary1(torch::Tensor a")
    return A + "\nint g_lc_pending = 0;\n" + B + C + D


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
wg_src = extract_wg(TX) + PRED
wg_cpp = ("void cdr_set(int64_t v);\nvoid h2p_pred(torch::Tensor src, torch::Tensor dst, double spin_us);\n"
          "void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, "
          "int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig);\n")
uk_src = grab(TL, "UK_SRC")
a_ = "#define WQ_LIST(X) X(32, 1, 1, 16, 8, 1, 4) X(128, 1, 1, 12, 8, 1, 4) X(32, 1, 3, 16, 16, 1, 4)"
assert uk_src.count(a_) == 1
uk_src = uk_src.replace(a_, a_ + " X(32, 1, 1, 16, 16, 1, 4)") + PRED
uk_cpp = grab(TL, "UK_CPP", raw=False) + "void h2p_pred(torch::Tensor src, torch::Tensor dst, double spin_us);\n"
a0 = TL.index("CT_DATA = 12288\nCT_BYTES")
ct_py = TL[a0:TL.index("def _residual_coefficients", a0)]
a1 = TL.index("def _uk__d9(units):")
uk_py = TL[a1:TL.index("def _uk_prepare_qkv(", a1)]

base = open("/home/ubuntu/okc-work/muse_bf16_proj/baseline.py").read()
assert base.count("def prepare(weights):") == 1
probe = r'''

# ---------------------------------------------------------------------------------------------------------------------
# H200 diagnostics probe (CHECK only, never scored): decode-layer pooler / unpooler kernels at T 8..32, see mk_probe_unp.py
import os as _os, time as _time, threading as _thr
_H2P_WG_SRC = ''' + repr(wg_src) + r'''
_H2P_WG_CPP = ''' + repr(wg_cpp) + r'''
_H2P_UK_SRC = ''' + repr(uk_src) + r'''
_H2P_UK_CPP = ''' + repr(uk_cpp) + r'''
_H2P_PY = ''' + repr(ct_py + "\n" + uk_py) + r'''


def _h2p():
    from torch.utils.cpp_extension import load_inline
    t0 = _time.time()
    _os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    mods, errs = {}, []

    def build(key, name, cpp, src, fns):
        try:
            mods[key] = load_inline(name, cpp_sources=cpp, cuda_sources=src, functions=fns,
                                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
        except Exception as e:
            errs.append(f"{key}: {e!r}"[:300])
    ths = [_thr.Thread(target=build, args=("wg", "h2p_wg_v1", _H2P_WG_CPP, _H2P_WG_SRC, ["cdr_set", "wgemmc", "h2p_pred"])),
           _thr.Thread(target=build, args=("uk", "h2p_uk_v1", _H2P_UK_CPP, _H2P_UK_SRC, ["wq_run", "h2p_pred"]))]
    for t in ths: t.start()
    for t in ths: t.join()
    print(f"H2P compiled {_time.time() - t0:.0f}s errs={errs}", flush=True)
    if errs:
        return
    wg, uk = mods["wg"], mods["uk"]
    ns = {"torch": torch, "os": _os}
    exec(_H2P_PY, ns)
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(99)
    wg.cdr_set(5)
    zb = torch.empty(0, device=dev)
    rs = torch.empty(0, device=dev, dtype=torch.int32)
    dbg = torch.zeros(0, dtype=torch.int64, device=dev)

    def bench(cfgs, rounds=7, npg=12, reps=8):
        # cfgs: list of (name, call(c), ncopy, base_key); base graphs: "p" = pred only, "pz" = zero + pred
        graphs = {}
        s = torch.cuda.Stream()
        for name, call, nc, bk in cfgs:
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

    def report(tag, tm, pairs):
        for name, bk in pairs:
            a, b = tm[name], tm[bk]
            med = a[len(a) // 2] - b[len(b) // 2]
            print(f"H2P {tag} {name:12s} {med:6.2f} us  [{a[0] - b[len(b) // 2]:.2f}..{a[-1] - b[len(b) // 2]:.2f}]", flush=True)

    # ---------------- unpooler: N 8192, K 4096 ----------------
    N, K = 8192, 4096
    Wu = [(torch.randn((N, K), generator=g, device=dev) / 64.0).to(torch.bfloat16) for _ in range(2)]
    ukp, ctp = [], []
    for W in Wu:
        comp = ns["_uk_compress_bf16"](W); cn = ns["_uk_compress_nat"](W)
        S, KB = comp["S"], comp["KB"]
        ukp.append((ns["_uk_wq_stream"](ns["_uk_wg_units"](cn["units"], 1), KB, 1),
                    ns["_uk_plan_wq"](S, KB, 1, 1, comp["rows"], comp["cols"], comp["hb"], 4).to(dev), KB, comp["base"]))
        ctp.append(ns["_ct_compress"](W))
    print(f"H2P unpooler packed {_time.time() - t0:.0f}s", flush=True)
    for T in (16, 32):
        x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16); xs = x.clone()
        ob = torch.empty((T, N), device=dev, dtype=torch.bfloat16)
        of = torch.zeros((T, N), device=dev)
        refs = [x.float() @ W.float().t() for W in Wu]

        def wq_call(xsv):
            def f(c):
                uk.h2p_pred(xs, x, 4.0)
                un, esc, KB_, b_ = ukp[c]
                uk.wq_run(un, x, ob, esc, KB_, b_, 32, 1, 1, 16, xsv, dbg, (1 << 16) | (4 << 20) | (1 << 24))
            return f

        def wc_call(prew):
            def f(c):
                of.zero_()
                wg.h2p_pred(xs, x, 4.0)
                wg.wgemmc(*ctp[c], x, of, of, N, N, 1, zb, prew, rs)
            return f

        def pz(c): of.zero_(); wg.h2p_pred(xs, x, 4.0)
        def pp(c): uk.h2p_pred(xs, x, 4.0)
        cfgs = [("wq_xs8", wq_call(8), 2, "p"), ("wq_xs16", wq_call(16), 2, "p"),
                ("wc_ms", wc_call(4 | (1 << 20)), 2, "pz"), ("wc_xnl", wc_call(4 | (1 << 19)), 2, "pz"),
                ("p", pp, 2, "p"), ("pz", pz, 2, "pz")]
        for name, call, nc, bk in cfgs[:4]:   # exactness first
            call(1); torch.cuda.synchronize()
            o = (ob if name.startswith("wq") else of).float()
            e = ((o - refs[1]).norm() / refs[1].norm()).item()
            print(f"H2P unp T={T} {name} relerr {e:.1e}", flush=True)
        tm = bench(cfgs)
        report(f"unp T={T}", tm, [(n, bk) for n, _, _, bk in cfgs[:4]])
    del Wu, ukp, ctp
    torch.cuda.empty_cache()
    # ---------------- pooler + router: N 4608 (N0 4096, N1 256), K 8192 ----------------
    N, K, N0, N1 = 4608, 8192, 4096, 256
    Wp = [(torch.randn((N, K), generator=g, device=dev) / 90.5).to(torch.bfloat16) for _ in range(2)]
    ctp = [ns["_ct_compress"](W) for W in Wp]
    print(f"H2P pooler packed {_time.time() - t0:.0f}s", flush=True)
    for T in (8, 16, 32):
        x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16); xs = x.clone()
        o0 = torch.zeros((T, N0), device=dev); o1 = torch.zeros((T, N1), device=dev)
        if T <= 8:
            pdef = 8 | (132 << 8) | (1 << 16) | (1 << 22) | (1 << 21) | (1 << 28); pnew = pdef | (1 << 29); nn = "xm"
        elif T <= 16:
            pdef = 8 | (132 << 8) | (1 << 22) | (1 << 21); pnew = pdef | (1 << 19); nn = "xnl"
        else:
            pdef = 4 | (2 << 16) | (1 << 22) | (1 << 21); pnew = pdef | (1 << 19); nn = "xnl"

        def pc(prew):
            def f(c):
                o0.zero_(); o1.zero_()
                wg.h2p_pred(xs, x, 4.0)
                wg.wgemmc(*ctp[c], x, o0, o1, N, N0, N1, zb, prew, rs)
            return f

        def pz2(c): o0.zero_(); o1.zero_(); wg.h2p_pred(xs, x, 4.0)
        cfgs = [("pool_def", pc(pdef), 2, "pz"), ("pool_" + nn, pc(pnew), 2, "pz"), ("pz", pz2, 2, "pz")]
        tm = bench(cfgs)
        report(f"pool T={T}", tm, [(n, bk) for n, _, _, bk in cfgs[:2]])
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
