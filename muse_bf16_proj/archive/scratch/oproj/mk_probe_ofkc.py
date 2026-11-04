#!/usr/bin/env python3
"""H200 CHECK probe (bf16_proj submission, never scored): the layer's o-proj at T = 1 / 8: final56 wgemm vs OFK (BF16 full-K
64-row) vs OFKC (12-bit CT row halves, XM-style mma.sync consumers, escapes at the store), predecessor with the max carveout
(spin, and spin + DRAM stream). usage: mk_probe_ofkc.py OUT"""
import sys, os
HERE = os.path.dirname(os.path.abspath(__file__))
LAYER = "/home/ubuntu/okc-work/muse_decode_layer/sub_final56.py"
out = sys.argv[1]
TL = open(LAYER).read()
a0 = TL.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
cu = TL[a0:TL.index('"""', a0)]
A = cu[:cu.index("__global__ void boundary1_kernel")]
i = cu.index("constexpr int BND_CTAS = 64;")
j = cu.index("constexpr int CT_DATA = 12288", i)
W = cu[i:j]
_a = cu.index("DEV void tma_3d(uint32_t dst"); _b = cu.index("template <int TN, int S, bool MS = false, bool XU = false, int XM = 0>", _a)
X3 = cu[_a:_b]
OFK = open(os.path.join(HERE, "ofk_min.cu")).read()
OFKC = open(os.path.join(HERE, "ofkc.cu")).read()
PRED = open(os.path.join(HERE, "pred2.cu")).read()
wg_src = A + "\nint g_lc_pending = 0;\n" + W + X3 + OFK + OFKC + PRED
wg_cpp = ("void cdr_set(int64_t v);\nvoid h2p_pred(torch::Tensor src, torch::Tensor dst, double spin_us, int64_t carve, torch::Tensor big, int64_t big_off, int64_t big_bytes, torch::Tensor sink);\n"
          "void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);\n"
          "void ofk(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap);\n"
          "void ofkc(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap, torch::Tensor eoff, torch::Tensor esc);\n")
p0 = TL.index("def _pack_tiles(w):")
p1 = TL.index("def _residual_coefficients(gate):", p0)
pk_py = TL[p0:p1] + open(os.path.join(HERE, "ofkc_pack.py")).read()
base = open("/home/ubuntu/okc-work/muse_bf16_proj/baseline.py").read()
PROBE_BODY = r'''

# H200 diagnostics probe (CHECK only, never scored): layer o-proj wgemm vs OFK vs OFKC, see scratch/oproj/mk_probe_ofkc.py
import os as _os, time as _time
_H2P_WG_SRC = @SRC@
_H2P_WG_CPP = @CPP@
_H2P_PY = @PY@


def _h2p():
    from torch.utils.cpp_extension import load_inline
    t0 = _time.time()
    _os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    wg = load_inline("h2p_ofkc_v1", cpp_sources=_H2P_WG_CPP, cuda_sources=_H2P_WG_SRC, functions=["cdr_set", "wgemm", "h2p_pred", "ofk", "ofkc"],
                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
    print(f"H2P compiled {_time.time() - t0:.0f}s", flush=True)
    ns = {"torch": torch}
    exec(_H2P_PY, ns)
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(99)
    zb = torch.empty(0, device=dev)
    N, K = 8192, 1024
    Ws = [(torch.randn((N, K), generator=g, device=dev) / 32.0).to(torch.bfloat16) for _ in range(4)]
    Wt = [ns["_pack_tiles"](W.contiguous()) for W in Ws]
    Wc = [ns["_ofkc_pack"](W.contiguous()) for W in Ws]
    print("H2P escapes per weight set " + " ".join(str(int(c[1][-1].item())) for c in Wc), flush=True)
    bad = 0
    for T in (1, 2, 5, 8):
        x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16)
        ref = x.double() @ Ws[1].double().t()
        for pc in (0, 2, 4):
            a = torch.full((T, N), float("nan"), device=dev)
            wg.ofkc(Wc[1][0], x, a, zb, pc, Wc[1][1], Wc[1][2]); torch.cuda.synchronize()
            e = ((a.double() - ref).norm() / ref.norm()).item()
            bad += int(not (e < 1e-5))
            if pc == 0: print(f"H2P ofkc T={T} relerr {e:.2e}", flush=True)
    print(f"H2P ofkc correctness bad {bad}", flush=True)

    def bench(cfgs, rounds=9, npg=12, reps=8):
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

    big = torch.empty(512 << 20, dtype=torch.uint8, device=dev).random_(0, 255)
    sink = torch.zeros(16, dtype=torch.int32, device=dev)
    for T in (1, 8):
        x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16); xs = x.clone()
        a = torch.zeros((T, N), device=dev)
        pw = (10 | ((2 | 128) << 8) | (116 << 24) | (1 << 23)) if T == 1 else (10 | ((4 | 128) << 8) | (132 << 24) | (1 << 23))
        for PL, MB in ((0.3, 0), (2.0, 0), (4.0, 0), (8.0, 0), (1.0, 8), (3.0, 16)):
            nb = MB << 20
            def fb(c, PL=PL, nb=nb):
                a.zero_(); wg.cdr_set(5); wg.h2p_pred(xs, x, PL, 100, big, (c % 4) * (128 << 20), nb, sink)
                wg.wgemm(Wt[c], x, a, a, N, N, 1, zb, pw)
            def mk(pc, PL=PL, nb=nb):
                def f(c):
                    a.zero_(); wg.h2p_pred(xs, x, PL, 100, big, (c % 4) * (128 << 20), nb, sink)
                    wg.ofk(Wt[c], x, a, zb, pc)
                return f
            def mkc(pc, PL=PL, nb=nb):
                def f(c):
                    a.zero_(); wg.h2p_pred(xs, x, PL, 100, big, (c % 4) * (128 << 20), nb, sink)
                    wg.ofkc(Wc[c][0], x, a, zb, pc, Wc[c][1], Wc[c][2])
                return f
            def pz(c, PL=PL, nb=nb):
                a.zero_(); wg.h2p_pred(xs, x, PL, 100, big, (c % 4) * (128 << 20), nb, sink)
            cfgs = [("base", fb, 4), ("ofk2", mk(2), 4), ("ofk4", mk(4), 4), ("ofkc2", mkc(2), 4), ("ofkc4", mkc(4), 4), ("ofkc8", mkc(8), 4), ("pz", pz, 4)]
            tm = bench(cfgs)
            bz = tm["pz"][len(tm["pz"]) // 2]
            print(f"H2P q T={T} spin {PL:.1f} stream {MB}MB " + " ".join(f"{nm} {tm[nm][len(tm[nm]) // 2] - bz:.2f}" for nm in ("base", "ofk2", "ofk4", "ofkc2", "ofkc4", "ofkc8")), flush=True)
    print(f"H2P done {_time.time() - t0:.0f}s", flush=True)
'''
probe = PROBE_BODY.replace("@SRC@", repr(wg_src)).replace("@CPP@", repr(wg_cpp)).replace("@PY@", repr(pk_py))
NEW_PREP = (
    "def prepare(weights):\n"
    "    try:\n"
    "        _h2p()\n"
    "    except Exception as e:\n"
    "        print(\"H2P ERROR\", repr(e)[:400], flush=True)\n"
    "    torch.cuda.synchronize()\n"
    "    torch.cuda.empty_cache()\n")
s = base.replace("def prepare(weights):\n", NEW_PREP, 1)
s = "# okc: problem=muse_bf16_proj\n" + s + probe
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()))
