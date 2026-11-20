# Skinny BF16 GEMM out[T, N] += x[T, K] @ W[N, K]^T for T <= 32 on mma.sync m16n8k16.
# Weights prepacked [slab of 16 rows][kstep of 16][32 lanes x 16 B] (A-fragment order).
# Each consumer warp streams its own contiguous stream-K range of (slab, kstep) units through a
# private ring of shared-memory slots filled by cp.async.bulk (mbarrier completion).
# x for the CTA's K band is staged in shared memory once; partial sums go out with fp32 red.
import torch
from torch.utils.cpp_extension import load_inline

CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <stdint.h>

#define DEV __device__ __forceinline__

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
    asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void mma16816(float* c, const uint4& a, uint32_t b0, uint32_t b1) {
    asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                 : "r"(a.x), "r"(a.y), "r"(a.z), "r"(a.w), "r"(b0), "r"(b1));
}
DEV void red_add(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }

// NT n-tiles of 8 tokens; NW consumer warps; S slots per warp; UPS units (512 B) per slot.
template <int NT, int NW, int S, int UPS>
__global__ void __launch_bounds__(NW * 32, 1)
gemv_tma_kernel(const uint8_t* __restrict__ wp, const __nv_bfloat16* __restrict__ x, float* __restrict__ out,
                int T, int N, int K, int KB, int cpb) {
    extern __shared__ __align__(128) unsigned char smem[];
    constexpr int SLOT = UPS * 512;
    const int KS = K / 16, KSB = KB / 16, NS = N / 16;
    const int band = blockIdx.x / cpb, c = blockIdx.x % cpb;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int TR = T < NT * 8 ? T : NT * 8;
    const int rstride = KB * 2 + 32;
    unsigned char* ring = smem;                                   // NW * S * SLOT
    uint64_t* bars = (uint64_t*)(smem + NW * S * SLOT);            // NW * S, then the x barrier
    unsigned char* xs = smem + NW * S * SLOT + NW * S * 8 + 128;  // TR rows
    xs = (unsigned char*)(((uintptr_t)xs + 127) & ~(uintptr_t)127);

    const int ub = NS * KSB;
    const int cbeg = (int)((long)ub * c / cpb), cend = (int)((long)ub * (c + 1) / cpb);
    const int wlen = cend - cbeg;
    const int wbeg = cbeg + (int)((long)wlen * warp / NW), wend = cbeg + (int)((long)wlen * (warp + 1) / NW);
    const int nst = (wend - wbeg + UPS - 1) / UPS;
    unsigned char* myring = ring + (size_t)warp * S * SLOT;
    uint64_t* mybar = bars + warp * S;

    // issue the copy for stage i of this warp (lane 0 only)
    auto issue = [&](int i) {
        int u0 = wbeg + i * UPS, u1 = min(wend, u0 + UPS);
        int slot = i % S;
        uint32_t bar = smem_u32(&mybar[slot]);
        uint32_t dst = smem_u32(myring + slot * SLOT);
        mbar_expect_tx(bar, (uint32_t)(u1 - u0) * 512u);
        int s = u0 / KSB, j = u0 % KSB;
        while (u0 < u1) {
            int n = min(u1 - u0, KSB - j);
            const uint8_t* src = wp + ((size_t)s * KS + (size_t)band * KSB + j) * 512;
            bulk_g2s(dst, src, (uint32_t)n * 512u, bar);
            dst += n * 512; u0 += n; ++s; j = 0;
        }
    };
    uint64_t* xbar = bars + NW * S;
    if (lane == 0) {
        for (int i = 0; i < S; i++) mbar_init(smem_u32(&mybar[i]), 1);
        if (warp == 0) mbar_init(smem_u32(xbar), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < S && i < nst; i++) issue(i);
    }
    __syncthreads();
    if (threadIdx.x == 0) {  // x band rows by bulk copy
        uint32_t xb_ = smem_u32(xbar);
        mbar_expect_tx(xb_, (uint32_t)TR * KB * 2);
        for (int n = 0; n < TR; n++)
            bulk_g2s(smem_u32(xs + (size_t)n * rstride), x + (size_t)n * K + (size_t)band * KB, (uint32_t)KB * 2, xb_);
    }
    mbar_wait(smem_u32(xbar), 0);

    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    const int tok = lane >> 2;
    const unsigned char* xb = xs + (size_t)tok * rstride + (lane & 3) * 8;
    int cur = wbeg / KSB, j = wbeg % KSB;
    auto flush = [&](int slab) {
        int r = lane >> 2, cc = (lane & 3) * 2;
        int row = slab * 16 + r;
        #pragma unroll
        for (int t = 0; t < NT; t++) {
            int n = t * 8 + cc;
            if (n < T) { red_add(out + (size_t)n * N + row, acc[t][0]); red_add(out + (size_t)n * N + row + 8, acc[t][2]); }
            if (n + 1 < T) { red_add(out + (size_t)(n + 1) * N + row, acc[t][1]); red_add(out + (size_t)(n + 1) * N + row + 8, acc[t][3]); }
            acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
        }
    };
    for (int i = 0; i < nst; i++) {
        int slot = i % S;
        mbar_wait(smem_u32(&mybar[slot]), (i / S) & 1);
        const unsigned char* sp = myring + slot * SLOT + lane * 16;
        int nu = min(UPS, wend - (wbeg + i * UPS));
        #pragma unroll 4
        for (int u = 0; u < nu; u++) {
            uint4 a = *(const uint4*)(sp + u * 512);
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                uint32_t b0 = 0, b1 = 0;
                if (t * 8 + tok < T) {
                    uint2 bb = *(const uint2*)(xb + (size_t)t * 8 * rstride + j * 32);
                    b0 = bb.x; b1 = bb.y;
                }
                mma16816(acc[t], a, b0, b1);
            }
            if (++j == KSB) { j = 0; flush(cur); ++cur; }
        }
        __syncwarp();
        if (lane == 0 && i + S < nst) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            issue(i + S);
        }
    }
    if (j != 0) flush(cur);
}

void gemv_tma(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t KB, int64_t cfg) {
    int T = x.size(0), K = x.size(1), N = out.size(1);
    int nb = K / KB;
    int cpb = 132 / nb;
    int NT = (T + 7) / 8; if (NT == 3) NT = 4;
    int TR = T < NT * 8 ? T : NT * 8;
    auto st = at::cuda::getCurrentCUDAStream();
    #define LAUNCH(NTV, NW, S, UPS) { auto k = gemv_tma_kernel<NTV, NW, S, UPS>; \
        size_t sm = (size_t)NW * S * UPS * 512 + NW * S * 8 + 8 + 256 + (size_t)TR * (KB * 2 + 32); \
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); \
        k<<<nb * cpb, NW * 32, sm, st>>>((const uint8_t*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), out.data_ptr<float>(), T, N, K, KB, cpb); }
    #define BYNT(NW, S, UPS) { if (NT == 1) LAUNCH(1, NW, S, UPS) else if (NT == 2) LAUNCH(2, NW, S, UPS) else LAUNCH(4, NW, S, UPS) }
    if (cfg == 0) BYNT(16, 2, 6)        // 96 KB ring
    else if (cfg == 1) BYNT(16, 3, 4)   // 96 KB ring
    else if (cfg == 2) BYNT(8, 3, 8)    // 96 KB ring
    else BYNT(12, 2, 8);                // 96 KB ring
}

// Dynamic chunks: each band's (slab, kstep) space is cut into chunks of CH units (CH divides KSB, so a chunk
// stays inside one slab); warps grab chunks from a per-band atomic counter. The TMA ring streams the warp's
// chunk sequence continuously (next chunk id grabbed when its first stage is issued).
template <int NT, int NW, int S, int UPS, int CH>
__global__ void __launch_bounds__(NW * 32, 1)
gemv_dyn_kernel(const uint8_t* __restrict__ wp, const __nv_bfloat16* __restrict__ x, float* __restrict__ out,
                int T, int N, int K, int KB, int cpb, int* __restrict__ ctr) {
    extern __shared__ __align__(128) unsigned char smem[];
    constexpr int SLOT = UPS * 512;
    constexpr int SPC = CH / UPS;          // stages per chunk
    const int KS = K / 16, KSB = KB / 16, NS = N / 16;
    const int band = blockIdx.x / cpb;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    const int TR = T < NT * 8 ? T : NT * 8;
    const int rstride = KB * 2 + 32;
    unsigned char* ring = smem;
    uint64_t* bars = (uint64_t*)(smem + NW * S * SLOT);
    int* cids = (int*)(smem + NW * S * SLOT + NW * S * 8 + 8);          // [NW][4]
    unsigned char* xs = smem + NW * S * SLOT + NW * S * 8 + 8 + NW * 16 + 128;
    xs = (unsigned char*)(((uintptr_t)xs + 127) & ~(uintptr_t)127);
    const int cpsl = KSB / CH;                 // chunks per slab
    const int nch = NS * cpsl;
    int* myc = cids + warp * 4;
    unsigned char* myring = ring + (size_t)warp * S * SLOT;
    uint64_t* mybar = bars + warp * S;
    uint64_t* xbar = bars + NW * S;
    int* bctr = ctr + band;
    // lane 0 only: stage i -> chunk seq i / SPC; grabs chunk ids lazily; returns false past the end
    auto issue = [&](int i) -> bool {
        int seq = i / SPC, off = (i % SPC) * UPS;
        if (off == 0) myc[seq & 3] = seq == 0 ? (blockIdx.x % cpb) * NW + warp : atomicAdd(bctr, 1) + cpb * NW;
        int c = myc[seq & 3];
        if (c >= nch) return false;
        int s = c / cpsl, j0 = (c % cpsl) * CH + off;
        int slot = i % S;
        uint32_t bar = smem_u32(&mybar[slot]);
        mbar_expect_tx(bar, (uint32_t)UPS * 512u);
        bulk_g2s(smem_u32(myring + slot * SLOT), wp + ((size_t)s * KS + (size_t)band * KSB + j0) * 512, (uint32_t)UPS * 512u, bar);
        return true;
    };
    int issued = 0;   // valid on lane 0: stages issued so far (stops at the first past-the-end chunk)
    bool more = true;
    if (lane == 0) {
        for (int i = 0; i < S; i++) mbar_init(smem_u32(&mybar[i]), 1);
        if (warp == 0) mbar_init(smem_u32(xbar), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < S && more; i++) { more = issue(i); if (more) ++issued; }
    }
    __syncthreads();
    if (threadIdx.x == 0) {
        uint32_t xb_ = smem_u32(xbar);
        mbar_expect_tx(xb_, (uint32_t)TR * KB * 2);
        for (int n = 0; n < TR; n++)
            bulk_g2s(smem_u32(xs + (size_t)n * rstride), x + (size_t)n * K + (size_t)band * KB, (uint32_t)KB * 2, xb_);
    }
    mbar_wait(smem_u32(xbar), 0);
    float acc[NT][4];
    #pragma unroll
    for (int t = 0; t < NT; t++) acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
    const int tok = lane >> 2;
    const unsigned char* xb = xs + (size_t)tok * rstride + (lane & 3) * 8;
    for (int i = 0; ; i++) {
        int n_issued = __shfl_sync(0xffffffffu, issued, 0);
        if (i >= n_issued) break;
        int seq = i / SPC, off = (i % SPC) * UPS;
        int c = myc[seq & 3];
        int s = c / cpsl, j0 = (c % cpsl) * CH + off;
        int slot = i % S;
        mbar_wait(smem_u32(&mybar[slot]), (i / S) & 1);
        const unsigned char* sp = myring + slot * SLOT + lane * 16;
        #pragma unroll
        for (int u = 0; u < UPS; u++) {
            uint4 a = *(const uint4*)(sp + u * 512);
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                uint32_t b0 = 0, b1 = 0;
                if (t * 8 + tok < T) {
                    uint2 bb = *(const uint2*)(xb + (size_t)t * 8 * rstride + (j0 + u) * 32);
                    b0 = bb.x; b1 = bb.y;
                }
                mma16816(acc[t], a, b0, b1);
            }
        }
        if (off + UPS == CH) {   // chunk done: flush slab s
            int r = lane >> 2, cc = (lane & 3) * 2;
            int row = s * 16 + r;
            #pragma unroll
            for (int t = 0; t < NT; t++) {
                int n = t * 8 + cc;
                if (n < T) { red_add(out + (size_t)n * N + row, acc[t][0]); red_add(out + (size_t)n * N + row + 8, acc[t][2]); }
                if (n + 1 < T) { red_add(out + (size_t)(n + 1) * N + row, acc[t][1]); red_add(out + (size_t)(n + 1) * N + row + 8, acc[t][3]); }
                acc[t][0] = acc[t][1] = acc[t][2] = acc[t][3] = 0.f;
            }
        }
        __syncwarp();
        if (lane == 0 && more) {
            asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
            more = issue(i + S);
            if (more) ++issued;
        }
        __syncwarp();
    }
}

void gemv_dyn(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor ctr, int64_t KB, int64_t cfg) {
    int T = x.size(0), K = x.size(1), N = out.size(1);
    int nb = K / KB;
    int cpb = 132 / nb;
    int NT = (T + 7) / 8; if (NT == 3) NT = 4;
    int TR = T < NT * 8 ? T : NT * 8;
    auto st = at::cuda::getCurrentCUDAStream();
    #define DLAUNCH(NTV, NW, S, UPS, CH) { auto k = gemv_dyn_kernel<NTV, NW, S, UPS, CH>; \
        size_t sm = (size_t)NW * S * UPS * 512 + NW * S * 8 + 8 + NW * 16 + 256 + (size_t)TR * (KB * 2 + 32); \
        cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm); \
        k<<<nb * cpb, NW * 32, sm, st>>>((const uint8_t*)wp.data_ptr(), (const __nv_bfloat16*)x.data_ptr(), out.data_ptr<float>(), T, N, K, KB, cpb, ctr.data_ptr<int>()); }
    #define DBYNT(NW, S, UPS, CH) { if (NT == 1) DLAUNCH(1, NW, S, UPS, CH) else if (NT == 2) DLAUNCH(2, NW, S, UPS, CH) else DLAUNCH(4, NW, S, UPS, CH) }
    if (cfg == 0) DBYNT(16, 3, 4, 8)
    else if (cfg == 1) DBYNT(16, 3, 4, 16)
    else if (cfg == 2) DBYNT(16, 3, 4, 32)
    else DBYNT(16, 2, 6, 24);
}
"""
CPP_SRC = "void gemv_tma(torch::Tensor wp, torch::Tensor x, torch::Tensor out, int64_t KB, int64_t cfg); void gemv_dyn(torch::Tensor wp, torch::Tensor x, torch::Tensor out, torch::Tensor ctr, int64_t KB, int64_t cfg);"

_mod = None
def mod():
    global _mod
    if _mod is None:
        _mod = load_inline("gemv_tma_dev3", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["gemv_tma", "gemv_dyn"],
                           extra_cuda_cflags=["-O3", "-arch=sm_90a", "-lineinfo"], verbose=False)
    return _mod

def pack_bf16(w):
    """W [N, K] bf16 -> [N/16, K/16, 32 lanes, 8 bf16] in mma A-fragment order."""
    N, K = w.shape
    t = w.view(N // 16, 16, K // 16, 16)
    lane = torch.arange(32, device=w.device)
    r = lane // 4
    c = (lane % 4) * 2
    q4 = (lane % 4) * 4  # mma k-slots 2q,2q+1 -> k 4q,4q+1; slots 2q+8,2q+9 -> k 4q+2,4q+3
    rows = torch.stack([r, r, r + 8, r + 8, r, r, r + 8, r + 8], 1)
    cols = torch.stack([q4, q4 + 1, q4, q4 + 1, q4 + 2, q4 + 3, q4 + 2, q4 + 3], 1)
    out = t[:, rows, :, cols]
    return out.permute(2, 3, 0, 1).contiguous()

def band_for(T, K):
    kb = K
    while T * kb * 2 > 131072 and kb > 512:
        kb //= 2
    return kb

if __name__ == "__main__":
    flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
    def graph_time(fn, reps=30):
        s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s): fn()
        torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g): fn()
        ts = []
        for _ in range(reps):
            flush.sum()
            a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record(); ts.append((a, b))
        torch.cuda.synchronize()
        v = sorted(a.elapsed_time(b) * 1e3 for a, b in ts); return v[len(v) // 2]
    z = torch.zeros(1, device="cuda"); fixed = graph_time(lambda: z.add_(1))
    zf = torch.zeros(16, device="cuda", dtype=torch.int32)
    tz = graph_time(lambda: zf.zero_()) - fixed
    m = mod()
    for name, (N, K) in {"qkv": (2304, 8192), "o": (8192, 1024), "pooler+r": (4608, 8192), "unpool_s": (1024, 4096), "unpool": (8192, 4096)}.items():
        w = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
        wp = pack_bf16(w)
        for T in (1, 8, 16, 32):
            x = torch.randn(T, K, device="cuda").to(torch.bfloat16)
            ref = x.float() @ w.float().T
            KB = band_for(T, K)
            out = torch.zeros(T, N, device="cuda")
            ts_ = graph_time(lambda: m.gemv_tma(wp, x, out, KB, 1)) - fixed
            res = [f"static {ts_:5.1f}"]
            ctr = torch.zeros(16, device="cuda", dtype=torch.int32)
            for cfg in (0, 1, 2, 3):
                out.zero_(); ctr.zero_()
                m.gemv_dyn(wp, x, out, ctr, KB, cfg); torch.cuda.synchronize()
                err = float((out - ref).norm() / ref.norm())
                t = graph_time(lambda: (ctr.zero_(), m.gemv_dyn(wp, x, out, ctr, KB, cfg))) - fixed - tz
                res.append(f"d{cfg} {t:5.1f} e{err:.0e}")
            mb = N * K * 2 / 1e6
            print(f"{name:9s} T={T:2d} | " + " | ".join(res) + f" | ({mb:.0f} MB)", flush=True)
