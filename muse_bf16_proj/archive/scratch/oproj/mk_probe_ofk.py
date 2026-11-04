#!/usr/bin/env python3
"""H200 CHECK probe (bf16_proj submission, never scored): the layer's o-proj (8192 x 1024 BF16 tiles) at T = 1 / 8 / 16 /
32: final56's wgemm vs OFK (full-K 64-row CTAs, scratch/oproj/ofk.cu) unpaced / paced, behind a PDL predecessor whose
smem carveout is the maximum (so the dependent CTAs co-reside and prefetch during it: the method fix of Nov 4 23:00).
usage: mk_probe_ofk.py OUT"""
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
OFK = open(os.path.join(HERE, "ofk.cu")).read()
PRED = r"""
__global__ void h2p_pred_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, int n16, long long spin) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
long long t0 = clock64();
if (threadIdx.x == 0) { while (clock64() - t0 < spin) {} }
__syncthreads();
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
void h2p_pred(torch::Tensor src, torch::Tensor dst, double spin_us, int64_t carve) {
int n16 = (int)(dst.numel() * dst.element_size() / 16);
static int last = -2;
if (carve != last) { cudaFuncSetAttribute(h2p_pred_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, (int)carve); last = (int)carve; }
h2p_pred_kernel<<<132, 128, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)src.data_ptr(), (uint4*)dst.data_ptr(), n16, (long long)(spin_us * 1980.0));
}
"""
wg_src = A + "\nint g_lc_pending = 0;\n" + W + X3 + OFK + PRED
wg_cpp = ("void cdr_set(int64_t v);\nvoid h2p_pred(torch::Tensor src, torch::Tensor dst, double spin_us, int64_t carve);\n"
          "void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);\n"
          "void ofk(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap);\n")
p0 = TL.index("def _pack_tiles(w):")
pk_py = TL[p0:TL.index("CT_DATA = 12288", p0)]
base = open("/home/ubuntu/okc-work/muse_bf16_proj/baseline.py").read()
PROBE_BODY = r'''

# H200 diagnostics probe (CHECK only, never scored): layer o-proj wgemm vs OFK, see scratch/oproj/mk_probe_ofk.py
import os as _os, time as _time
_H2P_WG_SRC = @SRC@
_H2P_WG_CPP = @CPP@
_H2P_PY = @PY@


def _h2p():
    from torch.utils.cpp_extension import load_inline
    t0 = _time.time()
    _os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    wg = load_inline("h2p_ofk_v1", cpp_sources=_H2P_WG_CPP, cuda_sources=_H2P_WG_SRC, functions=["cdr_set", "wgemm", "h2p_pred", "ofk"],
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
    bad = 0
    for T in (1, 3, 8, 9, 16, 17, 32):
        x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16)
        ref = x.float() @ Ws[1].float().t()
        for pc in (0, 4, 8):
            a = torch.full((T, N), float("nan"), device=dev)
            wg.ofk(Wt[1], x, a, zb, pc); torch.cuda.synchronize()
            e = ((a - ref).norm() / ref.norm()).item()
            bad += int(not (e < 1e-5))
    print(f"H2P ofk correctness bad {bad}", flush=True)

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

    for T in (1, 8, 16, 32):
        x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16); xs = x.clone()
        a = torch.zeros((T, N), device=dev)
        if T == 1:
            pw = 10 | ((2 | 128) << 8) | (116 << 24) | (1 << 23)
        elif T <= 8:
            pw = 10 | ((4 | 128) << 8) | (132 << 24) | (1 << 23)
        else:
            pw = 6 | (1 << 23)
        for PL in (0.3, 2.0, 4.0, 8.0):
            def fb(c, PL=PL):
                a.zero_(); wg.cdr_set(5); wg.h2p_pred(xs, x, PL, 100)
                wg.wgemm(Wt[c], x, a, a, N, N, 1, zb, pw)
            def mk(pc, PL=PL):
                def f(c):
                    a.zero_(); wg.h2p_pred(xs, x, PL, 100)
                    wg.ofk(Wt[c], x, a, zb, pc)
                return f
            def pz(c, PL=PL):
                a.zero_(); wg.h2p_pred(xs, x, PL, 100)
            cfgs = [("base", fb, 4), ("ofk0", mk(0), 4), ("ofk4", mk(4), 4), ("ofk8", mk(8), 4), ("pz", pz, 4)]
            tm = bench(cfgs)
            bz = tm["pz"][len(tm["pz"]) // 2]
            print(f"H2P o T={T} pred {PL:.1f} " + " ".join(f"{nm} {tm[nm][len(tm[nm]) // 2] - bz:.2f}" for nm in ("base", "ofk0", "ofk4", "ofk8"))
                  + f"  [base {tm['base'][0] - bz:.2f}..{tm['base'][-1] - bz:.2f}]", flush=True)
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
