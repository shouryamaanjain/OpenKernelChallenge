# Skinny BF16 GEMM out[T, N] (+)= x[T, K] @ W[N, K]^T for T <= 32, on mma.sync m16n8k16.
# Weights prepacked so each lane's 16-byte load is its A fragment for one 16x16 tile.
# x staged in shared memory in B-fragment order for a K band; stream-K split of (slab, kstep)
# units over CTAs; per-CTA shared accumulators, then fp32 atomics to global.
import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

DEV uint4 ldg_nc(const void* p) {
    uint4 v;
    asm volatile("ld.global.nc.L1::no_allocate.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}
DEV void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}

template <int NT>
struct Acc { float v[NT][4]; };

// NT: n-tiles of 8 tokens. NWARP warps per CTA. U: units per batch. Double-buffered register batches.
template <int NT, int NWARP, int U, int MODE>
__global__ void __launch_bounds__(NWARP * 32, 1)
gemv_mma_kernel(const uint4* __restrict__ wp, const __nv_bfloat16* __restrict__ x, float* __restrict__ out,
                int T, int N, int K, int KB, int cpb) {
    extern __shared__ __align__(16) unsigned char smem[];
    const int KS = K / 16, KSB = KB / 16, NS = N / 16;
    const int band = blockIdx.x / cpb, c = blockIdx.x % cpb;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int rstride = KB * 2 + 16;  // bytes
    const int TR = T < NT * 8 ? T : NT * 8;   // staged rows
    float* acc_s = (float*)(smem + (size_t)TR * rstride);
    const int ub = NS * KSB;
    const int cbeg = (int)((long)ub * c / cpb), cend = (int)((long)ub * (c + 1) / cpb);
    const int s_first = cbeg / KSB;
    const int nslab = (cend - 1) / KSB - s_first + 1;
    const int wlen = cend - cbeg;
    const int wbeg = cbeg + (int)((long)wlen * warp / NWARP), wend = cbeg + (int)((long)wlen * (warp + 1) / NWARP);
    const uint4* wbase = wp + (size_t)band * KSB * 32 + lane;
    int s_ld = wbeg / KSB, j_ld = wbeg % KSB;
    int u_ld = wbeg;
    uint4 a0[U], a1[U];
    auto load_batch = [&](uint4 (&a)[U]) {
        #pragma unroll
        for (int i = 0; i < U; i++) {
            if (u_ld < wend) {
                a[i] = ldg_nc(wbase + ((size_t)s_ld * KS + j_ld) * 32);
                if (++j_ld == KSB) { j_ld = 0; ++s_ld; }
                ++u_ld;
            }
        }
    };
    load_batch(a0);   // weights first: independent of x
    if (!(MODE & 2)) {
        const int cpr = KB / 8;
        const int total = TR * cpr;
        constexpr int PER = 4;
        for (int i0 = threadIdx.x; i0 < total; i0 += NWARP * 32 * PER) {
            uint4 v[PER];
            #pragma unroll
            for (int p = 0; p < PER; p++) {
                int i = i0 + p * NWARP * 32;
                int n = i / cpr, ch = i % cpr;
                if (i < total) v[p] = *(const uint4*)(x + (size_t)n * K + band * KB + ch * 8);
            }
            #pragma unroll
            for (int p = 0; p < PER; p++) {
                int i = i0 + p * NWARP * 32;
                int n = i / cpr, ch = i % cpr;
                if (i < total) *(uint4*)(smem + (size_t)n * rstride + ch * 16) = v[p];
            }
        }
    }
    if (!(MODE & 8)) for (int i = threadIdx.x; i < nslab * 16 * NT * 8; i += NWARP * 32) acc_s[i] = 0.f;
    __syncthreads();

    Acc<NT> acc;
    #pragma unroll
    for (int t = 0; t < NT; t++) acc.v[t][0] = acc.v[t][1] = acc.v[t][2] = acc.v[t][3] = 0.f;
    const int tok = lane >> 2;
    const unsigned char* xb = smem + (size_t)tok * rstride + (lane & 3) * 4;
    int cur = wbeg / KSB;
    int j_mm = wbeg % KSB;
    int u_mm = wbeg;
    auto flush = [&](int slab) {
        if (MODE & 8) {  // write to global with native red (no shared CAS)
            int r = lane >> 2, cc = (lane & 3) * 2;
            int row = slab * 16 + r;
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                int n = t * 8 + cc;
                if (n < T) { atomicAdd(out + (size_t)n * N + row, acc.v[t][0]); atomicAdd(out + (size_t)n * N + row + 8, acc.v[t][2]); }
                if (n + 1 < T) { atomicAdd(out + (size_t)(n + 1) * N + row, acc.v[t][1]); atomicAdd(out + (size_t)(n + 1) * N + row + 8, acc.v[t][3]); }
                acc.v[t][0] = acc.v[t][1] = acc.v[t][2] = acc.v[t][3] = 0.f;
            }
            return;
        }
        float* a = acc_s + (size_t)(slab - s_first) * 16 * NT * 8;
        int r = lane >> 2, cc = (lane & 3) * 2;
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            if (t * 8 + cc < T) {
                atomicAdd(a + r * NT * 8 + t * 8 + cc, acc.v[t][0]);
                atomicAdd(a + (r + 8) * NT * 8 + t * 8 + cc, acc.v[t][2]);
            }
            if (t * 8 + cc + 1 < T) {
                atomicAdd(a + r * NT * 8 + t * 8 + cc + 1, acc.v[t][1]);
                atomicAdd(a + (r + 8) * NT * 8 + t * 8 + cc + 1, acc.v[t][3]);
            }
            acc.v[t][0] = acc.v[t][1] = acc.v[t][2] = acc.v[t][3] = 0.f;
        }
    };
    auto compute_batch = [&](const uint4 (&a)[U]) {
        #pragma unroll
        for (int i = 0; i < U; i++) {
            if (u_mm < wend) {
                #pragma unroll
                for (int t = 0; t < NT; t++) {
                    uint32_t b0 = 0, b1 = 0;
                    if (t * 8 + tok < T) {
                        const unsigned char* p = xb + (size_t)t * 8 * rstride + j_mm * 32;
                        b0 = *(const uint32_t*)p; b1 = *(const uint32_t*)(p + 16);
                    }
                    if (MODE & 1) { acc.v[t][0] += __int_as_float(a[i].x ^ b0); acc.v[t][1] += __int_as_float(a[i].y ^ b1); acc.v[t][2] += __int_as_float(a[i].z); acc.v[t][3] += __int_as_float(a[i].w); }
                    else mma16816(acc.v[t], a[i], b0, b1);
                }
                ++u_mm;
                if (++j_mm == KSB) { j_mm = 0; flush(cur); ++cur; }
            }
        }
    };
    while (u_mm < wend) {
        load_batch(a1);
        compute_batch(a0);
        if (u_mm >= wend) break;
        load_batch(a0);
        compute_batch(a1);
    }
    if (j_mm != 0) flush(cur);
    if (MODE & 8) return;
    __syncthreads();
    if (MODE & 4) return;
    for (int i = threadIdx.x; i < nslab * 16 * NT * 8; i += NWARP * 32) {
        int n = i % (NT * 8), r = (i / (NT * 8)) % 16, sl = i / (16 * NT * 8);
        int row = (s_first + sl) * 16 + r;
        if (n < T && row < N) atomicAdd(out + (size_t)n * N + row, acc_s[i]);
    }
}

void gemv_mma(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t KB, int64_t nwarp_sel, int64_t u_sel, int64_t mode) {
    int T = x.size(0), K = x.size(1), N = out.size(1);
    int nb = K / KB;
    int cpb = 132 / nb;
    int NT = (T + 7) / 8; if (NT == 3) NT = 4;
    int KSB = KB / 16;
    int ub = (N / 16) * KSB;
    int maxslab = (ub / cpb + KSB - 1) / KSB + 2;
    int TR = T < NT * 8 ? T : NT * 8;
    size_t sm = (size_t)TR * (KB * 2 + 16) + (size_t)maxslab * 16 * NT * 8 * 4;
    auto st = at::cuda::getCurrentCUDAStream();
    #define LAUNCH(NTV, NW, UU) { auto k = mode == 0 ? gemv_mma_kernel<NTV, NW, UU, 0> : mode == 8 ? gemv_mma_kernel<NTV, NW, UU, 8> : mode == 9 ? gemv_mma_kernel<NTV, NW, UU, 9> : mode == 10 ? gemv_mma_kernel<NTV, NW, UU, 10> : gemv_mma_kernel<NTV, NW, UU, 7>; \
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); \
        k<<<nb * cpb, NW * 32, sm, st>>>((const uint4*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), out.data_ptr<float>(), T, N, K, KB, cpb); }
    #define BYNT(NW, UU) { if (NT == 1) LAUNCH(1, NW, UU) else if (NT == 2) LAUNCH(2, NW, UU) else LAUNCH(4, NW, UU) }
    if (u_sel == 8) BYNT(16, 8) else BYNT(16, 4)
}
"""
CPP_SRC = "void gemv_mma(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t KB, int64_t nwarp_sel, int64_t u_sel, int64_t mode);"

_mod = None
def mod():
    global _mod
    if _mod is None:
        _mod = load_inline("gemv_mma_dev", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["gemv_mma"],
                           extra_cuda_cflags=["-O3", "-arch=sm_90a", "-lineinfo"], verbose=False)
    return _mod

def pack_bf16(w):
    """W [N, K] bf16 -> [N/16, K/16, 32 lanes, 8 bf16] in mma A-fragment order."""
    N, K = w.shape
    t = w.view(N // 16, 16, K // 16, 16)  # [s, r, j, c]
    lane = torch.arange(32, device=w.device)
    r = lane // 4
    c = (lane % 4) * 2
    # per lane: (r,c),(r,c+1),(r+8,c),(r+8,c+1),(r,c+8),(r,c+9),(r+8,c+8),(r+8,c+9)
    rows = torch.stack([r, r, r + 8, r + 8, r, r, r + 8, r + 8], 1)  # [32, 8]
    cols = torch.stack([c, c + 1, c, c + 1, c + 8, c + 9, c + 8, c + 9], 1)
    out = t[:, rows, :, cols]  # advanced indexing -> [32, 8, s, j]
    return out.permute(2, 3, 0, 1).contiguous()

if __name__ == "__main__":
    flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
    def graph_time(fn, reps=30):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            fn()
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        ts = []
        for _ in range(reps):
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record()
            ts.append((a, b))
        torch.cuda.synchronize()
        v = sorted(a.elapsed_time(b) * 1e3 for a, b in ts)
        return v[len(v) // 2]
    z = torch.zeros(1, device="cuda")
    fixed = graph_time(lambda: z.add_(1))
    m = mod()
    for name, (N, K) in {"qkv": (2304, 8192), "pooler": (4096, 8192)}.items():
        w = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
        wp = pack_bf16(w)
        for T in (1, 32):
            x = torch.randn(T, K, device="cuda").to(torch.bfloat16)
            KB = min(K, 98304 // max(8, ((T + 7) // 8) * 8) // 1024 * 1024)
            while K % KB: KB -= 1024
            out = torch.zeros(T, N, device="cuda")
            res = []
            for mode in (0, 8, 9, 10, 7):
                t = graph_time(lambda: m.gemv_mma(wp, x, out, KB, 16, 8, mode)) - fixed
                res.append(f"mode{mode} {t:5.1f}us {N * K * 2 / t / 1e6:4.2f}TB/s")
            print(f"{name} T={T}: " + " | ".join(res))
