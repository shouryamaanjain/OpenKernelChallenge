#!/usr/bin/env python3
# repeated-run exactness stress for a wgemmc path (uses wgh.py's build via import trick: re-exec its compile part)
import os, sys, torch, time
sys.argv = [sys.argv[0]] + sys.argv[1:]
import argparse
ap = argparse.ArgumentParser()
ap.add_argument("--base"); ap.add_argument("--tag"); ap.add_argument("--T", type=int); ap.add_argument("--prew-or", default="0")
ap.add_argument("--runs", type=int, default=300); ap.add_argument("--N", type=int, default=4608); ap.add_argument("--N0", type=int, default=4096)
ap.add_argument("--K", type=int, default=8192); ap.add_argument("--pred", type=float, default=2.0)
a = ap.parse_args()
from torch.utils.cpp_extension import load_inline
src = open("wgh.py").read()
TXT = open(a.base).read()
ns = {"TXT": TXT}
exec(src[src.index("def extract(txt):"):src.index("cu = extract(TXT)")], ns)
cu = ns["extract"](TXT)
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
CPP = ("void cdr_set(int64_t v);\nvoid wgh_grid(int64_t g);\nvoid wgh_pred(torch::Tensor src, torch::Tensor dst, double spin_us);\n"
       "void wgemmc(torch::Tensor wpk, torch::Tensor esc_off, torch::Tensor esc, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, "
       "int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew, torch::Tensor rsig);\n")
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
ext = load_inline("wst_" + a.tag, cpp_sources=CPP, cuda_sources=cu, functions=["cdr_set", "wgh_grid", "wgemmc", "wgh_pred"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
a0 = TXT.index("CT_DATA = 12288\nCT_BYTES"); nsp = {"torch": torch}
exec(TXT[a0:TXT.index("def _residual_coefficients", a0)], nsp)
dev = torch.device("cuda"); torch.manual_seed(5)
ext.cdr_set(5)
T, N, N0, K = a.T, a.N, a.N0, a.K
N1 = 256
W = (torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16)
tiles, eo, es = nsp["_ct_compress"](W)
x = torch.randn(T, K, device=dev).to(torch.bfloat16); xs = x.clone()
o0 = torch.zeros(T, N0, device=dev); o1 = torch.zeros(T, N1, device=dev)
ref = x.float() @ W.float().t(); r0 = ref[:, :N0]; r1 = torch.zeros(T, N1, device=dev)
if N > N0: r1.index_add_(1, torch.arange(N - N0, device=dev) % N1, ref[:, N0:])
if T <= 8: p = 8 | ((4 | 128) << 8) | (1 << 16) | (1 << 22) | (1 << 21) | (1 << 28)
elif T <= 16: p = 8 | ((4 | 128) << 8) | (1 << 22) | (1 << 21)
else: p = 4 | (2 << 16) | (1 << 22) | (1 << 21)
p |= int(a.prew_or, 0)
zb = torch.empty(0, device=dev); rs = torch.empty(0, device=dev, dtype=torch.int32)
errs = []
outs = []
for r in range(a.runs):
    o0.zero_(); o1.zero_()
    if a.pred > 0: ext.wgh_pred(xs, x, a.pred)
    ext.wgemmc(tiles, eo, es, x, o0, o1, N, N0, N1, zb, p, rs)
    torch.cuda.synchronize()
    e0 = ((o0 - r0).norm() / r0.norm()).item(); e1 = ((o1 - r1).norm() / r1.norm()).item() if N > N0 else 0.0
    errs.append(max(e0, e1))
    if r < 2: outs.append((o0.clone(), o1.clone()))
    else:
        d = max((o0 - outs[0][0]).abs().max().item(), (o1 - outs[0][1]).abs().max().item())
        if d > 1e-3: print(f"run {r}: max dev vs run0 {d:.3e} err {errs[-1]:.2e}", flush=True)
errs.sort()
print(f"[{a.tag}] T={T} prew_or={a.prew_or} runs={a.runs}: err median {errs[len(errs)//2]:.2e} max {errs[-1]:.2e}", flush=True)
