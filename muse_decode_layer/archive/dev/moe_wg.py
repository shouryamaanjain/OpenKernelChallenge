# Large-T MoE (NVFP4 W4A16) on WGMMA: D[64 rows x N tokens] = W[64 x 4096] (decoded into registers,
# RS mode A operand) x X^T (N tokens x 4096, bf16, K-major in shared memory, 128B swizzle).
# Work unit = (item = expert + its routes (N <= 128), row block of 64 rows = 4 slabs); full K per unit.
# One warpgroup per CTA; units handed out by an atomic counter (hot items first).
#  up:   rows of W13 (slab = 8 gate + 8 up rows) -> epilogue silu(gate)*up -> inter (bf16, slot order)
#  down: rows of W2 -> y fp32 [row][4096]
import torch
from torch.utils.cpp_extension import load_inline

NS = (8, 16, 32, 64, 96)


def wgmma_asm(n):
    nreg = n // 2
    outs = ", ".join(f"%{i}" for i in range(nreg))
    a0 = nreg
    s = f'''DEV void wgmma_n{n}(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{
    asm volatile("{{\\n.reg .pred p;\\nsetp.ne.b32 p, 1, 0;\\n"
        "wgmma.mma_async.sync.aligned.m64n{n}k16.f32.bf16.bf16 {{{outs}}}, {{%{a0},%{a0+1},%{a0+2},%{a0+3}}}, %{a0+4}, p, 1, 1, 0;\\n}}\\n"
        : '''
    s += ", ".join(f'"+f"(d[{i}])' for i in range(nreg))
    s += ''' : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
'''
    return s


CUDA_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <cuda.h>
#include <cudaTypedefs.h>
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
DEV void cp_async16(uint32_t dst, const void* src, bool valid) {
    int sz = valid ? 16 : 0;
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;" :: "r"(dst), "l"(src), "r"(sz) : "memory");
}
DEV void cp_commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
template <int N> DEV void cp_wait() { asm volatile("cp.async.wait_group %0;" :: "n"(N) : "memory"); }
DEV uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEV uint32_t mulhi(uint32_t a, uint32_t b) { uint32_t d; asm("mul.hi.u32 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
DEV uint32_t imad(uint32_t a, uint32_t b, uint32_t c) { uint32_t d; asm("mad.lo.u32 %0, %1, %2, %3;" : "=r"(d) : "r"(a), "r"(b), "r"(c)); return d; }
DEV void decode8(uint32_t w, uint32_t s_lo, uint32_t s_hi, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
    const uint32_t M = 0x81C081C0u;
    uint32_t p0 = w & M;
    uint32_t p1 = (w * 8u) & M;
    uint32_t p2 = (w * 64u) & M;
    uint32_t t1 = w * 2u, t2 = mulhi(w, 1u << 29), t3 = mulhi(w, 1u << 25);
    uint32_t p3 = (t1 & 0x80008000u) | (t2 & 0x01800180u) | (t3 & 0x00400040u);
    r0 = hmul2(p0, s_lo); r1 = hmul2(p1, s_hi); r2 = hmul2(p2, s_lo); r3 = hmul2(p3, s_hi);
}
DEV uint32_t scale_b(uint32_t w, uint32_t sel) { return imad(__byte_perm(w, 0u, sel), 0x00100010u, 0x76007600u); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
// K-major, 128B swizzle, SBO = 1024 B (8 rows x 128 B)
DEV uint64_t make_desc(uint32_t saddr) {
    uint64_t d = 0;
    d |= (uint64_t)((saddr >> 4) & 0x3FFF);
    d |= (uint64_t)(1024 >> 4) << 32;
    d |= (uint64_t)1 << 62;
    return d;
}

@@WGMMA@@

constexpr int NEXP = 32;
constexpr int QB = 576;
constexpr int MAXR = 2048;
constexpr int MAXITEM = 96;
constexpr int NMAX = 96;
constexpr int SQ = 2;                          // quads per stage
constexpr int NSTG = 3;                        // stages

struct Items {
    int n_items, total_routes;
    int item_e[MAXITEM], item_st[MAXITEM], item_n[MAXITEM], item_unit0[MAXITEM + 1];
};

struct TMaps { CUtensorMap m[5]; };   // box heights 8, 16, 32, 64, 96

DEV int slot_of(int k) { int q = k >> 2, i = k & 3; return (i < 2) ? (q * 2 + i) : (8 + q * 2 + (i - 2)); }
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint2 lds64(uint32_t a) { uint2 v; asm volatile("ld.shared.v2.u32 {%0,%1}, [%2];" : "=r"(v.x), "=r"(v.y) : "r"(a)); return v; }

DEV void decode_quad(uint32_t qaddr, int lane, uint32_t (&A)[4][4]) {
    uint4 wv = lds128(qaddr + lane * 16);
    uint2 sv = lds64(qaddr + 512 + (lane >> 2) * 8);
    const uint32_t words[4] = {wv.x, wv.y, wv.z, wv.w};
    #pragma unroll
    for (int j = 0; j < 4; j++) {
        uint32_t sw = j < 2 ? sv.x : sv.y;
        uint32_t b0sel = (j & 1) * 2;
        decode8(words[j], scale_b(sw, 0x4440u | b0sel), scale_b(sw, 0x4440u | (b0sel + 1)), A[j][0], A[j][1], A[j][2], A[j][3]);
    }
}

// NB = box rows reserved per activation tile (max N of this instantiation); 4 slabs (64 rows) per unit, warp w = slab w.
template <int NB> struct Geo {
    static constexpr int WBYTES = 4 * SQ * QB;                 // 4608
    static constexpr int ABYTES = ((SQ * NB * 128 + 1023) / 1024) * 1024;
    static constexpr int STG = ((ABYTES + WBYTES + 1023) / 1024) * 1024;
};

template <bool UP, int N, int NB>
DEV void run_unit(const uint8_t* __restrict__ wp, const float* __restrict__ gs, const CUtensorMap* map,
                  void* __restrict__ out, const Items& I, int item, int rb, unsigned char* smem, uint64_t* full, int& ctr) {
    using GG = Geo<NB>;
    constexpr int NSLAB = UP ? 512 : 256;
    constexpr int NSTAGE_U = 64 / SQ;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int e = I.item_e[item], st = I.item_st[item], n = I.item_n[item];
    const size_t ebytes = (size_t)NSLAB * 64 * QB;
    const uint8_t* wexp = wp + (size_t)e * ebytes;
    const uint32_t sbase = smem_u32(smem);
    auto issue = [&](int s) {
        const int slot = (ctr + s) % NSTG;
        const uint32_t sb = sbase + slot * GG::STG;
        const uint32_t bar = smem_u32(&full[slot]);
        mbar_expect_tx(bar, GG::WBYTES + SQ * N * 128);
        const int q0 = s * SQ, band = q0 >> 4, ql = q0 & 15;
        #pragma unroll
        for (int sl = 0; sl < 4; sl++) {
            const uint8_t* src = wexp + (((size_t)band * NSLAB + (4 * rb + sl)) * 16 + ql) * QB;
            bulk_g2s(sb + GG::ABYTES + sl * SQ * QB, src, SQ * QB, bar);
        }
        #pragma unroll
        for (int qq = 0; qq < SQ; qq++) tma_2d(sb + qq * NB * 128, map, (q0 + qq) * 64, st, bar);
    };
    if (tid == 0) {
        #pragma unroll
        for (int s = 0; s < NSTG; s++) issue(s);
    }
    float acc[N / 2];
    #pragma unroll
    for (int i = 0; i < N / 2; i++) acc[i] = 0.f;
    uint32_t A[2][4][4];
    #pragma unroll 1
    for (int s = 0; s < NSTAGE_U; s++) {
        const int sg = ctr + s, slot = sg % NSTG;
        mbar_wait(smem_u32(&full[slot]), (sg / NSTG) & 1);
        const uint32_t sb = sbase + slot * GG::STG;
        #pragma unroll
        for (int qq = 0; qq < SQ; qq++) {
            decode_quad(sb + GG::ABYTES + warp * SQ * QB + qq * QB, lane, A[qq]);
            const uint64_t d0 = make_desc(sb + qq * NB * 128);
            wg_fence();
            #pragma unroll
            for (int j = 0; j < 4; j++) wgmma_dispatch<N>(acc, A[qq][j][0], A[qq][j][1], A[qq][j][2], A[qq][j][3], d0 + 2 * j);
            wg_commit();
            wg_wait<1>();
            if (qq == 0 && s >= 1 && s - 1 + NSTG < NSTAGE_U && tid == 0) issue(s - 1 + NSTG);
        }
    }
    wg_wait<0>();
    ctr += NSTAGE_U;
    __syncthreads();
    const float g = gs[e];
    const int q4 = lane & 3, r = lane >> 2;
    const int slab = 4 * rb + warp;
    if (UP) {
        __nv_bfloat16* tile = (__nv_bfloat16*)smem;   // [N][32 features]
        #pragma unroll
        for (int i = 0; i < N / 8; i++)
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                int col = 8 * i + 2 * q4 + c;
                float lo = acc[4 * i + c] * g, hi = acc[4 * i + 2 + c] * g;
                int lf = warp * 8 + r;
                int pos = (lf & ~15) | slot_of(lf & 15);
                tile[col * 32 + pos] = __float2bfloat16(lo / (1.f + __expf(-lo)) * hi);
            }
        __syncthreads();
        for (int c = threadIdx.x; c < n * 4; c += 128) {
            int col = c >> 2, ch = c & 3;
            *(uint4*)((__nv_bfloat16*)out + (size_t)(st + col) * 4096 + rb * 32 + ch * 8) = *(const uint4*)(tile + col * 32 + ch * 8);
        }
    } else {
        float* tile = (float*)smem;   // [N][64 rows]
        #pragma unroll
        for (int i = 0; i < N / 8; i++)
            #pragma unroll
            for (int c = 0; c < 2; c++) {
                int col = 8 * i + 2 * q4 + c;
                tile[col * 64 + warp * 16 + r] = acc[4 * i + c] * g;
                tile[col * 64 + warp * 16 + 8 + r] = acc[4 * i + 2 + c] * g;
            }
        __syncthreads();
        for (int c = threadIdx.x; c < n * 16; c += 128) {
            int col = c >> 4, ch = c & 15;
            *(float4*)((float*)out + (size_t)(st + col) * 4096 + rb * 64 + ch * 4) = *(const float4*)(tile + col * 64 + ch * 4);
        }
    }
    (void)slab;
    __syncthreads();
}

// SMALL: items with n <= 32 (64-row units, up to 4 CTAs/SM); LARGE: n > 32 (N in {64, 96}, 2 CTAs/SM).
template <bool UP, bool LARGE>
__global__ void __launch_bounds__(128, LARGE ? 2 : 4)
moe_wg_kernel(const uint8_t* __restrict__ wp, const float* __restrict__ gs, const __grid_constant__ TMaps maps,
              void* __restrict__ out, const int* __restrict__ items_dev, int* __restrict__ counter) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    __shared__ uint64_t full[NSTG];
    __shared__ Items I;
    __shared__ int next_unit;
    for (int k = threadIdx.x; k < (int)(sizeof(Items) / 4); k += blockDim.x) ((int*)&I)[k] = items_dev[k];
    if (threadIdx.x == 0) {
        for (int s = 0; s < NSTG; s++) mbar_init(smem_u32(&full[s]), 1);
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int k = 0; k < 5; k++) asm volatile("prefetch.tensormap [%0];" :: "l"((uint64_t)&maps.m[k]) : "memory");
    }
    __syncthreads();
    constexpr int RB = UP ? 128 : 64;   // 64-row blocks per item
    // items are sorted by n descending: large items first. This kernel handles its class only.
    int i0 = 0, i1 = I.n_items;
    if (LARGE) { i1 = 0; while (i1 < I.n_items && I.item_n[i1] > 32) ++i1; }
    else { while (i0 < I.n_items && I.item_n[i0] > 32) ++i0; }
    const int total = (i1 - i0) * RB;
    int ctr = 0;
    if (threadIdx.x == 0) next_unit = atomicAdd(counter, 1);
    __syncthreads();
    while (true) {
        int u = next_unit;
        if (u >= total) break;
        __syncthreads();
        if (threadIdx.x == 0) next_unit = atomicAdd(counter, 1);
        int item = i0 + u / RB, rb = u % RB;
        int n = I.item_n[item];
        if (LARGE) {
            if (n <= 64) run_unit<UP, 64, 96>(wp, gs, &maps.m[3], out, I, item, rb, smem, full, ctr);
            else run_unit<UP, 96, 96>(wp, gs, &maps.m[4], out, I, item, rb, smem, full, ctr);
        } else {
            if (n <= 8) run_unit<UP, 8, 32>(wp, gs, &maps.m[0], out, I, item, rb, smem, full, ctr);
            else if (n <= 16) run_unit<UP, 16, 32>(wp, gs, &maps.m[1], out, I, item, rb, smem, full, ctr);
            else run_unit<UP, 32, 32>(wp, gs, &maps.m[2], out, I, item, rb, smem, full, ctr);
        }
    }
}

// Prep: items from ids (one CTA), compact route rows; Xs[row][slot-ordered k] = x[token(row)] for w13.
__global__ void moe_wg_prep_kernel(const int* __restrict__ ids, const int* __restrict__ local_start_p, int T,
                                   int* __restrict__ items_dev, int* __restrict__ inv, int* __restrict__ counters, int min_n) {
    __shared__ int wcnt[MAXR / 32][NEXP];
    __shared__ int cnt_e[NEXP], start_e[NEXP];
    const int n = T * 8, nch = (n + 31) / 32;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5, nw = blockDim.x >> 5;
    const int ls = local_start_p[0];
    for (int k = threadIdx.x; k < nch * NEXP; k += blockDim.x) (&wcnt[0][0])[k] = 0;
    __syncthreads();
    for (int c = warp; c < nch; c += nw) {
        int i = c * 32 + lane;
        int e = i < n ? ((ids[i] - ls) % 256 + 256) % 256 : 255;
        unsigned m = __match_any_sync(0xffffffffu, e);
        if (e < NEXP && __popc(m & ((1u << lane) - 1)) == 0) wcnt[c][e] = __popc(m);
    }
    __syncthreads();
    if (threadIdx.x < 32) {
        int run = 0;
        for (int c = 0; c < nch; c++) { int v = wcnt[c][lane]; wcnt[c][lane] = run; run += v; }
        int inc = run;
        #pragma unroll
        for (int o = 1; o < 32; o <<= 1) { int v = __shfl_up_sync(0xffffffffu, inc, o); if (lane >= o) inc += v; }
        cnt_e[lane] = run; start_e[lane] = inc - run;
        __syncwarp();
        if (lane == 0) {
            Items* I = (Items*)items_dev;
            int ni = 0;
            for (int e = 0; e < NEXP; e++)
                if (cnt_e[e] > min_n)
                for (int c0 = 0; c0 < cnt_e[e] && ni < MAXITEM; c0 += NMAX) {
                    I->item_e[ni] = e; I->item_st[ni] = start_e[e] + c0; I->item_n[ni] = min(NMAX, cnt_e[e] - c0); ++ni;
                }
            // sort items by n descending (insertion sort, ni <= 96)
            for (int a = 1; a < ni; a++) {
                int ke = I->item_e[a], ks = I->item_st[a], kn = I->item_n[a], b = a - 1;
                while (b >= 0 && I->item_n[b] < kn) { I->item_e[b + 1] = I->item_e[b]; I->item_st[b + 1] = I->item_st[b]; I->item_n[b + 1] = I->item_n[b]; --b; }
                I->item_e[b + 1] = ke; I->item_st[b + 1] = ks; I->item_n[b + 1] = kn;
            }
            I->n_items = ni;
            I->total_routes = start_e[NEXP - 1] + cnt_e[NEXP - 1];
            counters[0] = 0; counters[1] = 0; counters[2] = 0; counters[3] = 0;
        }
    }
    __syncthreads();
    for (int c = warp; c < nch; c += nw) {
        int i = c * 32 + lane;
        int e = i < n ? ((ids[i] - ls) % 256 + 256) % 256 : 255;
        unsigned m = __match_any_sync(0xffffffffu, e);
        if (e < NEXP) inv[i] = start_e[e] + wcnt[c][e] + __popc(m & ((1u << lane) - 1));
        else if (i < n) inv[i] = -1;
    }
}

// Xs[inv[route]][slot order] = x[route / 8][k]  (x in natural K order, bf16 [T, 4096])
__global__ void moe_wg_gather_kernel(const __nv_bfloat16* __restrict__ x, const int* __restrict__ inv, __nv_bfloat16* __restrict__ xs) {
    const int route = blockIdx.x;
    const int row = inv[route];
    if (row < 0) return;
    const __nv_bfloat16* src = x + (size_t)(route >> 3) * 4096;
    for (int p = threadIdx.x; p < 4096; p += blockDim.x) {
        int g = p & ~15, s = p & 15;
        // slot s holds actual k = map(s)
        int k = s < 8 ? ((s >> 1) * 4 + (s & 1)) : (((s - 8) >> 1) * 4 + 2 + (s & 1));
        xs[(size_t)row * 4096 + p] = src[g + k];
    }
}

void moe_wg_prep(torch::Tensor ids, torch::Tensor ls, torch::Tensor items, torch::Tensor inv, torch::Tensor counters, int64_t min_n) {
    int T = ids.size(0);
    moe_wg_prep_kernel<<<1, 512, 0, at::cuda::getCurrentCUDAStream()>>>(ids.data_ptr<int>(), ls.data_ptr<int>(), T,
        items.data_ptr<int>(), inv.data_ptr<int>(), counters.data_ptr<int>(), (int)min_n);
}
void moe_wg_gather(torch::Tensor x, torch::Tensor inv, torch::Tensor xs) {
    moe_wg_gather_kernel<<<inv.size(0), 256, 0, at::cuda::getCurrentCUDAStream()>>>((const __nv_bfloat16*)x.data_ptr(),
        inv.data_ptr<int>(), (__nv_bfloat16*)xs.data_ptr());
}
static PFN_cuTensorMapEncodeTiled_v12000 get_encode() {
    static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
    if (!fn) {
        cudaDriverEntryPointQueryResult q;
        cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
        TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
    }
    return fn;
}
static void make_maps(TMaps& M, const void* base, int rows) {
    const int boxes[5] = {8, 16, 32, 64, 96};
    for (int k = 0; k < 5; k++) {
        cuuint64_t dims[2] = {4096, (cuuint64_t)rows};
        cuuint64_t strides[1] = {4096 * 2};
        cuuint32_t box[2] = {64, (cuuint32_t)boxes[k]};
        cuuint32_t estr[2] = {1, 1};
        CUresult r = get_encode()(&M.m[k], CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, estr,
                                   CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                   CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
        TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
    }
}
template <bool UP, bool LARGE>
static void launch_wg(torch::Tensor& wp, torch::Tensor& gs, const TMaps& M, torch::Tensor& out, torch::Tensor& items, int* counter) {
    constexpr int NB = LARGE ? 96 : 32;
    size_t sm = (size_t)NSTG * Geo<NB>::STG + 1024;
    int grid = 132 * (LARGE ? 2 : 4);
    auto k = moe_wg_kernel<UP, LARGE>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    k<<<grid, 128, sm, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)wp.data_ptr(), gs.data_ptr<float>(), M,
        out.data_ptr(), items.data_ptr<int>(), counter);
    cudaError_t e = cudaGetLastError();
    TORCH_CHECK(e == cudaSuccess, "moe_wg launch: ", cudaGetErrorString(e));
}
void moe_wg(torch::Tensor wp, torch::Tensor gs, torch::Tensor xin, torch::Tensor out, torch::Tensor items, torch::Tensor counter, int64_t up) {
    TMaps M;
    make_maps(M, xin.data_ptr(), xin.size(0));
    int* c = counter.data_ptr<int>();   // [2]: large, small
    if (up) { launch_wg<true, true>(wp, gs, M, out, items, c); launch_wg<true, false>(wp, gs, M, out, items, c + 1); }
    else { launch_wg<false, true>(wp, gs, M, out, items, c); launch_wg<false, false>(wp, gs, M, out, items, c + 1); }
}
"""

_dispatch = "template <int N> DEV void wgmma_dispatch(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc);\n"
for n in NS:
    _dispatch += f"template <> DEV void wgmma_dispatch<{n}>(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {{ wgmma_n{n}(d, a0, a1, a2, a3, desc); }}\n"
CUDA_SRC = CUDA_SRC.replace("@@WGMMA@@", "".join(wgmma_asm(n) for n in NS) + _dispatch)

CPP_SRC = """
void moe_wg_prep(torch::Tensor ids, torch::Tensor ls, torch::Tensor items, torch::Tensor inv, torch::Tensor counters, int64_t min_n);
void moe_wg_gather(torch::Tensor x, torch::Tensor inv, torch::Tensor xs);
void moe_wg(torch::Tensor wp, torch::Tensor gs, torch::Tensor xin, torch::Tensor out, torch::Tensor items, torch::Tensor counter, int64_t up);
"""

_mod = None
def mod():
    global _mod
    if _mod is None:
        import os
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _mod = load_inline("moe_wg_dev9", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC,
                           functions=["moe_wg_prep", "moe_wg_gather", "moe_wg"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"], verbose=False)
    return _mod


if __name__ == "__main__":
    import sys, json
    sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer/dev")
    from run import load_module, gen
    import moe_dev2
    ref = load_module("/work/muse_decode_layer/reference.py", "reference")
    import nvfp4
    w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
    m = mod()
    w13p = moe_dev2.pack_experts(w["w13"], w["w13_sf"], True)
    w2p = moe_dev2.pack_experts(w["w2"], w["w2_sf"], False)
    gs13 = (w["w13_gs"].float() * 128.0).contiguous()
    gs2 = (w["w2_gs"].float() * 128.0).contiguous()
    flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
    def graph_time(fn, reps=20):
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
    z0 = torch.zeros(1, device="cuda"); fixed = graph_time(lambda: z0.add_(1))
    cases = json.load(open("/work/muse_decode_layer/cases.json"))["benchmarks"]
    perm = torch.tensor([0, 1, 4, 5, 8, 9, 12, 13, 2, 3, 6, 7, 10, 11, 14, 15], device="cuda")
    for idx in (4, 8, 10, 11):
        c = cases[idx]
        d = gen(ref, c, w, seed=c["seed"])
        f = ref.ref_front(d, w)
        T = d["config"]["tokens"]
        ids = f["biased"].topk(8, dim=-1).indices.to(torch.int32).contiguous()
        x = (ref._rms(f["h"] @ w["pooler"].float().T) * (1 + w["pre_expert_norm"].float())).to(torch.bfloat16)
        ls = d["local_start"]
        loc = (ids.long() - int(ls)) % 256
        inter_ref, y_ref = {}, {}
        for e in torch.unique(loc).tolist():
            if e >= 32: continue
            tok, slot = (loc == e).nonzero(as_tuple=True)
            W13 = nvfp4.dequantize(w["w13"][e], w["w13_sf"][e], w["w13_gs"][e])
            h = x[tok].float() @ W13.T
            inter = (torch.nn.functional.silu(h[:, :4096]) * h[:, 4096:]).to(torch.bfloat16)
            W2 = nvfp4.dequantize(w["w2"][e], w["w2_sf"][e], w["w2_gs"][e])
            y = inter.float() @ W2.T
            for i in range(len(tok)):
                r = int(tok[i]) * 8 + int(slot[i]); inter_ref[r] = inter[i].float(); y_ref[r] = y[i]
        items = torch.zeros(4 * (2 + 4 * 96 + 1), dtype=torch.int32, device="cuda")
        inv = torch.full((T * 8,), -1, dtype=torch.int32, device="cuda")
        counters = torch.zeros(4, dtype=torch.int32, device="cuda")
        xs = torch.empty(T * 8, 4096, dtype=torch.bfloat16, device="cuda")
        inter_s = torch.empty(T * 8, 4096, dtype=torch.bfloat16, device="cuda")
        yw = torch.empty(T * 8, 4096, dtype=torch.float32, device="cuda")
        def run():
            m.moe_wg_prep(ids, ls, items, inv, counters, 0)
            m.moe_wg_gather(x, inv, xs)
            m.moe_wg(w13p, gs13, xs, inter_s, items, counters[0:2], 1)
            m.moe_wg(w2p, gs2, inter_s, yw, items, counters[2:4], 0)
        run(); torch.cuda.synchronize()
        invc = inv.cpu()
        e1 = e2 = n1 = n2 = 0.0
        for r, v in inter_ref.items():
            row = int(invc[r])
            got = inter_s[row].float().view(256, 16)
            nat = torch.empty_like(got); nat[:, perm] = got
            e1 += float((nat.reshape(-1) - v).pow(2).sum()); n1 += float(v.pow(2).sum())
            e2 += float((yw[row] - y_ref[r]).pow(2).sum()); n2 += float(y_ref[r].pow(2).sum())
        cnts = sorted([int(v) for v in torch.bincount(loc[loc < 32], minlength=32).tolist() if v > 0], reverse=True)
        t = graph_time(run) - fixed
        tu = graph_time(lambda: m.moe_wg(w13p, gs13, xs, inter_s, items, counters[0:1], 1)) - fixed
        mb = len(cnts) * 28.3
        print(f"{c['load']} {c['layer']} T={T} experts={len(cnts)} counts={cnts[:5]}.. inter err {(e1/n1)**0.5:.2e} y err {(e2/n2)**0.5:.2e} | all {t:.1f} us ({mb / t:.2f} TB/s) up-only {tu:.1f} us", flush=True)
