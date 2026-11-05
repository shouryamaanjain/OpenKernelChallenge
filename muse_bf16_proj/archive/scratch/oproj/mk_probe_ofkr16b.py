#!/usr/bin/env python3
"""H200 CHECK probe v2 (contention: the predecessor streams 8-32 MB of DRAM while the o-proj prefetches): the layer's o-proj (8192 x 1024 BF16 tiles) at T = 1 / 8 / 16 /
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
OFK = open(os.path.join(HERE, "ofk.cu")).read() + open(os.path.join(HERE, "ofkr.cu")).read()
PRED = r"""
__global__ void h2p_pred_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, int n16, long long spin,
const uint4* __restrict__ big, long long nbig16, uint4* __restrict__ sink) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
long long t0 = clock64();
if (threadIdx.x == 0) { while (clock64() - t0 < spin) {} }
__syncthreads();
uint4 acc = make_uint4(0, 0, 0, 0);
for (long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x; i < nbig16; i += (long long)gridDim.x * blockDim.x * 4) {
uint4 v[4];
#pragma unroll
for (int u = 0; u < 4; u++) { const long long k = i + (long long)u * gridDim.x * blockDim.x; v[u] = k < nbig16 ? __ldcs(big + k) : make_uint4(0, 0, 0, 0); }
#pragma unroll
for (int u = 0; u < 4; u++) { acc.x ^= v[u].x; acc.y ^= v[u].y; acc.z ^= v[u].z; acc.w ^= v[u].w; }
}
if (acc.x == 0x12345678u && acc.y == 0x9abcdef0u) sink[0] = acc;
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
void h2p_pred(torch::Tensor src, torch::Tensor dst, double spin_us, int64_t carve, torch::Tensor big, int64_t big_off, int64_t big_bytes, torch::Tensor sink) {
int n16 = (int)(dst.numel() * dst.element_size() / 16);
static int last = -2;
if (carve != last) { cudaFuncSetAttribute(h2p_pred_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, (int)carve); last = (int)carve; }
h2p_pred_kernel<<<132, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)src.data_ptr(), (uint4*)dst.data_ptr(), n16, (long long)(spin_us * 1980.0),
(const uint4*)((const char*)big.data_ptr() + big_off), big_bytes / 16, (uint4*)sink.data_ptr());
}
"""
wg_src = A + "\nint g_lc_pending = 0;\n" + W + X3 + OFK + PRED
wg_cpp = ("void cdr_set(int64_t v);\nvoid h2p_pred(torch::Tensor src, torch::Tensor dst, double spin_us, int64_t carve, torch::Tensor big, int64_t big_off, int64_t big_bytes, torch::Tensor sink);\n"
          "void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);\n"
          "void ofk(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap);\n"
          "void ofkr(torch::Tensor wpk, torch::Tensor x, torch::Tensor out, torch::Tensor zbuf, int64_t pcap);\n")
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
    wg = load_inline("h2p_ofkr_v5", cpp_sources=_H2P_WG_CPP, cuda_sources=_H2P_WG_SRC, functions=["cdr_set", "wgemm", "h2p_pred", "ofk", "ofkr"],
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
    badr = 0
    for T in [1, 3, 8, 9, 12, 16, 17, 24, 32] * 10:
        x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16)
        ref = x.float() @ Ws[1].float().t()
        for pc in (0, 2, 4, 512 | 2, 512 | 4):
            a = torch.full((T, N), float("nan"), device=dev)
            wg.ofkr(Wt[1], x, a, zb, pc); torch.cuda.synchronize()
            e = ((a - ref).norm() / ref.norm()).item()
            badr += int(not (e < 1e-5))
    print(f"H2P ofkr correctness bad {badr}", flush=True)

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
    for T in (16, 32):
        x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16); xs = x.clone()
        a = torch.zeros((T, N), device=dev)
        if T == 1:
            pw = 10 | ((2 | 128) << 8) | (116 << 24) | (1 << 23)
        elif T <= 8:
            pw = 10 | ((4 | 128) << 8) | (132 << 24) | (1 << 23)
        else:
            pw = 6 | (1 << 23)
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
            def mkr(pc, PL=PL, nb=nb):
                def f(c):
                    a.zero_(); wg.h2p_pred(xs, x, PL, 100, big, (c % 4) * (128 << 20), nb, sink)
                    wg.ofkr(Wt[c], x, a, zb, pc)
                return f
            def pz(c, PL=PL, nb=nb):
                a.zero_(); wg.h2p_pred(xs, x, PL, 100, big, (c % 4) * (128 << 20), nb, sink)
            cfgs = [("base", fb, 4), ("o2p2", mk(2 | 512), 4), ("r2p2", mkr(2 | 512), 4), ("r2p4", mkr(4 | 512), 4), ("r4p2", mkr(2), 4), ("pz", pz, 4)]
            tm = bench(cfgs)
            bz = tm["pz"][len(tm["pz"]) // 2]
            print(f"H2P r T={T} spin {PL:.1f} stream {MB}MB pz {bz:.2f} " + " ".join(f"{nm} {tm[nm][len(tm[nm]) // 2] - bz:.2f}" for nm in ("base", "o2p2", "r2p2", "r2p4", "r4p2")), flush=True)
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
