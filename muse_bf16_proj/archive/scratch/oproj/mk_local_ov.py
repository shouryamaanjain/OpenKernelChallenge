#!/usr/bin/env python3
"""Local check: does the o-proj wgemm overlap (PDL pre-wait prefetch) a spin predecessor?
Builds the layer's wgemm from a layer submission + a pred kernel with optional max-smem carveout.
usage: mk_local_ov.py LAYER OUT"""
import sys
LAYER, out = sys.argv[1], sys.argv[2]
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
void h2p_pred(torch::Tensor src, torch::Tensor dst, double spin_us, int64_t carve) {
int n16 = (int)(dst.numel() * dst.element_size() / 16);
static int last = -2;
if (carve != last) { cudaFuncSetAttribute(h2p_pred_kernel, cudaFuncAttributePreferredSharedMemoryCarveout, (int)carve); last = (int)carve; }
h2p_pred_kernel<<<132, 128, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)src.data_ptr(), (uint4*)dst.data_ptr(), n16, (long long)(spin_us * 1755.0));
}
"""
src = A + "\nint g_lc_pending = 0;\n" + W + PRED
cpp = ("void cdr_set(int64_t v);\nvoid h2p_pred(torch::Tensor src, torch::Tensor dst, double spin_us, int64_t carve);\n"
       "void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);\n")
p0 = TL.index("def _pack_tiles(w):")
pk = TL[p0:TL.index("CT_DATA = 12288", p0)]
open(out, "w").write("SRC = " + repr(src) + "\nCPP = " + repr(cpp) + "\nPK = " + repr(pk) + "\n")
print(out, len(src))
