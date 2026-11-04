#!/usr/bin/env python3
"""H200 CHECK probe (bf16_proj submission, never scored): the layer's o-proj wgemm (8192 x 1024 BF16 tiles) at
T = 1 / 8 / 16 / 32, final56 instance vs OXL (first-fill x by plain loads), 4 us PDL predecessor, interleaved medians.
usage: mk_probe_ox.py OUT"""
import sys

LAYER = "/home/ubuntu/okc-work/muse_bf16_proj/scratch/wgemmc/sub_oxl56.py"
out = sys.argv[1]
TL = open(LAYER).read()
a0 = TL.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
cu = TL[a0:TL.index('"""', a0)]
A = cu[:cu.index("__global__ void boundary1_kernel")]
i = cu.index("constexpr int BND_CTAS = 64;")
j = cu.index("constexpr int CT_DATA = 12288", i)
W = cu[i:j]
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
wg_src = A + "\nint g_lc_pending = 0;\n" + W + PRED
wg_cpp = ("void cdr_set(int64_t v);\nvoid h2p_pred(torch::Tensor src, torch::Tensor dst, double spin_us);\n"
          "void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);\n")
p0 = TL.index("def _pack_tiles(w):")
pk_py = TL[p0:TL.index("CT_DATA = 12288", p0)]
base = open("/home/ubuntu/okc-work/muse_bf16_proj/baseline.py").read()

PROBE_BODY = r'''

# H200 diagnostics probe (CHECK only, never scored): layer o-proj wgemm OXL, see mk_probe_ox.py
import os as _os, time as _time
_H2P_WG_SRC = @SRC@
_H2P_WG_CPP = @CPP@
_H2P_PY = @PY@


def _h2p():
    from torch.utils.cpp_extension import load_inline
    t0 = _time.time()
    _os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
    wg = load_inline("h2p_ox_v2", cpp_sources=_H2P_WG_CPP, cuda_sources=_H2P_WG_SRC, functions=["cdr_set", "wgemm", "h2p_pred"],
                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
    print(f"H2P compiled {_time.time() - t0:.0f}s", flush=True)
    ns = {"torch": torch}
    exec(_H2P_PY, ns)
    dev = torch.device("cuda")
    g = torch.Generator(device=dev).manual_seed(99)
    zb = torch.empty(0, device=dev)
    N, K = 8192, 1024
    Ws = [(torch.randn((N, K), generator=g, device=dev) / 32.0).to(torch.bfloat16) for _ in range(2)]
    Wt = [ns["_pack_tiles"](W.contiguous()) for W in Ws]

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

    for T, PL in ((1, 4.0), (8, 4.0), (16, 4.0), (32, 4.0), (1, 1.0), (8, 1.0), (16, 1.0), (32, 1.0), (8, 0.3), (16, 0.3), (32, 0.3)):
        x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16); xs = x.clone()
        a = torch.zeros((T, N), device=dev)
        if T <= 8:
            og_ = 116 if T == 1 else 132
            cap = (2 if T == 1 else 4) | 128
            pw = 10 | (cap << 8) | (og_ << 24) | (1 << 23)
        else:
            pw = 6 | (1 << 23)

        def mk(cdr):
            def f(c):
                a.zero_(); wg.cdr_set(cdr); wg.h2p_pred(xs, x, PL)
                wg.wgemm(Wt[c], x, a, a, N, N, 1, zb, pw)
            return f

        def pz(c):
            a.zero_(); wg.h2p_pred(xs, x, PL)
        for nm, cdr in ((("base", 5), ("oxl", 13)) if PL == 4.0 else ()):
            mk(cdr)(1); torch.cuda.synchronize()
            ref = x.float() @ Ws[1].float().t()
            print(f"H2P o T={T} {nm} relerr {((a - ref).norm() / ref.norm()).item():.1e}", flush=True)
        cfgs = [("base", mk(5), 2), ("oxl", mk(13), 2), ("pz", pz, 2)]
        tm = bench(cfgs)
        bz = tm["pz"][len(tm["pz"]) // 2]
        for nm in ("base", "oxl"):
            v = tm[nm]
            print(f"H2P o T={T} pred {PL:.1f} {nm:5s} {v[len(v) // 2] - bz:6.2f} us  [{v[0] - bz:.2f}..{v[-1] - bz:.2f}]", flush=True)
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
