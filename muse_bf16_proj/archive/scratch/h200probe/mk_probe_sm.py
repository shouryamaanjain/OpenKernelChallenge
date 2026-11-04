#!/usr/bin/env python3
"""H200 CHECK probe (bf16_proj submission, never scored): where do the T<=8 pooler+router XM wgemmc's ~4 us above the
DRAM floor go? Timing-only ablation twins of final56's XM instance (outputs wrong by design, never selectable):
  ABL 1 = consumers skip the x-landed wait | 2 = no flush / fl_last / drains | 4 = no escape loop | 8 = no HMMA
plus runtime prew variants (pre-PDL prefetch depth nw0, pcap, pdec) and XM2. Each config: 4 us PDL predecessor that
writes x, then the kernel; time beyond a predecessor-only graph. usage: mk_probe_xm.py OUT
"""
import sys

LAYER = "/home/ubuntu/okc-work/muse_bf16_proj/scratch/wgemmc/sub_xe56f.py"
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
import importlib.util as _ilu
_sp = _ilu.spec_from_file_location("vtr", "/home/ubuntu/okc-work/muse_bf16_proj/scratch/wgemmc/v_trace.py"); _vt = _ilu.module_from_spec(_sp); _sp.loader.exec_module(_vt)
D = D.replace("constexpr int CT_DATA = 12288,", "static int g_wgh_grid = 132;\nconstexpr int CT_DATA = 12288,", 1)
D = _vt.patch(D)
D = D.replace("if (tid == 0) TRC(63, 0);", "if (tid == 0) { TRC(63, 0); long long g_; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(g_)); g_trc[((int)blockIdx.x * 64 + 61) * 4 + 0] = g_; unsigned sm_; asm volatile(\"mov.u32 %0, %%smid;\" : \"=r\"(sm_)); g_trc[((int)blockIdx.x * 64 + 61) * 4 + 2] = sm_; }", 1)
D = D.replace("run(UP + r0, UP + r1);\nrun(u0, u1);\nif (tid == 0) TRC(63, 2);", "run(UP + r0, UP + r1);\nrun(u0, u1);\nif (tid == 0) { TRC(63, 2); long long g_; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(g_)); g_trc[((int)blockIdx.x * 64 + 61) * 4 + 1] = g_; }", 1)
wg_src = A + "\nint g_lc_pending = 0;\n" + B + C + D + PRED
wg_cpp = ("void cdr_set(int64_t v);\nvoid h2p_pred(torch::Tensor src, torch::Tensor dst, double spin_us);\ntorch::Tensor wgh_trc();\n"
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
    wg = load_inline("h2p_wgtr_v2", cpp_sources=_H2P_WG_CPP, cuda_sources=_H2P_WG_SRC, functions=["cdr_set", "wgemmc", "h2p_pred", "wgh_trc"],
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
    ctx = [(t, e, ns["_ct_esc_cta"](e, es)) for (t, e, es) in ctp]
    print("H2P esc per-CTA table ok", all(c[2] is not None for c in ctx), int(ctp[0][1][-1]), flush=True)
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

    import statistics as stt
    FAST = set(list(range(32, 44)) + list(range(78, 88)) + [126, 127])
    for T, nm in ((8, "xm"), (16, "def16")):
        x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16); xs = x.clone()
        o0 = torch.zeros((T, N0), device=dev); o1 = torch.zeros((T, N1), device=dev)
        pw = (8 | ((4 | 128) << 8) | (1 << 16) | (1 << 22) | (1 << 21) | (1 << 28) | (1 << 29)) if T <= 8 else (8 | ((4 | 128) << 8) | (1 << 22) | (1 << 21))
        U = (N // 128) * (K // 64)
        runs = []
        for run in range(4):
            for rep in range(3):
                o0.zero_(); o1.zero_(); wg.h2p_pred(xs, x, 4.0); wg.wgemmc(*ctp[(run + rep) % 2], x, o0, o1, N, N0, N1, zb, pw, rs)
            torch.cuda.synchronize()
            tr = wg.wgh_trc().view(132, 64, 4).cpu()
            g0 = min(tr[b, 61, 0].item() for b in range(132))
            per = {}
            for b in range(132):
                t0_ = tr[b, 63, 0].item(); nu = (U * (b + 1)) // 132 - (U * b) // 132
                F = [tr[b, i, 1].item() - t0_ for i in range(min(nu, 63))]
                iv = (F[-1] - F[8]) / max(1, len(F) - 9)
                per[int(tr[b, 61, 2].item())] = (tr[b, 61, 1].item() - g0, iv, F[0])
            runs.append(per)
            ef = [v[0] for k, v in per.items() if k in FAST]; eo = [v[0] for k, v in per.items() if k not in FAST]
            vf = [v[1] for k, v in per.items() if k in FAST]; vo = [v[1] for k, v in per.items() if k not in FAST]
            print(f"H2P SM {nm} run{run}: end ns fast {stt.median(ef):.0f} other {stt.median(eo):.0f} max {max(v[0] for v in per.values()):.0f} | iv fast {stt.median(vf):.0f} other {stt.median(vo):.0f} | nsm {len(per)}", flush=True)
        sms = sorted(set.intersection(*[set(r) for r in runs]))
        import math
        def corr(a, b):
            ma, mb = sum(a) / len(a), sum(b) / len(b)
            va = math.sqrt(sum((x - ma) ** 2 for x in a)); vb = math.sqrt(sum((y - mb) ** 2 for y in b))
            return sum((x - ma) * (y - mb) for x, y in zip(a, b)) / (va * vb + 1e-9)
        cs = [corr([runs[i][s][1] for s in sms], [runs[j][s][1] for s in sms]) for i in range(4) for j in range(i + 1, 4)]
        ce = [corr([runs[i][s][0] for s in sms], [runs[j][s][0] for s in sms]) for i in range(4) for j in range(i + 1, 4)]
        mean_iv = {s: sum(r[s][1] for r in runs) / 4 for s in sms}
        slow = sorted(sms, key=lambda s: -mean_iv[s])[:12]; fast = sorted(sms, key=lambda s: mean_iv[s])[:12]
        print(f"H2P SM {nm}: run-to-run corr iv {min(cs):.2f}..{max(cs):.2f} end {min(ce):.2f}..{max(ce):.2f} | slowest SMs {slow} | fastest {fast}", flush=True)
        print(f"H2P SM {nm}: mean iv by SM (cyc) min {min(mean_iv.values()):.0f} med {stt.median(mean_iv.values()):.0f} max {max(mean_iv.values()):.0f}", flush=True)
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
