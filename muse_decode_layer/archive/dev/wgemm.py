"""Stream-K WGMMA skinny GEMM prototype: out[T, N] (fp32, pre-zeroed) += x[T, K] @ W[N, K]^T.
W and x by TMA (128B swizzle), wgmma m64nTNk16 SS, 2 consumer warpgroups (128 rows) + 1 producer warp.
usage: python wgemm.py  (correctness + timing vs current gemv)"""
import os, sys, time
import torch
from torch.utils.cpp_extension import load_inline

os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")

SRC = r"""
#include <cuda.h>
#include <cuda_runtime.h>
#include <cuda_bf16.h>
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cudaTypedefs.h>
#define DEV __device__ __forceinline__
#define PDL_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define PDL_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")

DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
    asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
    asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
    asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
                 :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                 :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
DEV void red_add(float* p, float v) { asm volatile("red.global.add.f32 [%0], %1;" :: "l"(p), "f"(v) : "memory"); }
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV uint64_t make_desc(uint32_t saddr) {
    uint64_t d = 0;
    d |= (uint64_t)((saddr >> 4) & 0x3FFF);
    d |= (uint64_t)1 << 16;               // LBO (unused for swizzled K-major)
    d |= (uint64_t)(1024 >> 4) << 32;     // SBO: 8 rows x 128 B
    d |= (uint64_t)1 << 62;               // 128B swizzle
    return d;
}

template <int TN> struct WG;
#define WG_SS(TN, NREG, REGS, ARGS) \
template <> struct WG<TN> { \
    static DEV void mma(float* d, uint64_t a, uint64_t b) { \
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n" \
            "wgmma.mma_async.sync.aligned.m64n" #TN "k16.f32.bf16.bf16 {" REGS "}, %" #NREG ", %" #NREG "+1, p, 1, 1, 0, 0;\n}\n" \
            : ARGS : "l"(a), "l"(b)); } };
#define R4(i) "+f"(d[i]), "+f"(d[i+1]), "+f"(d[i+2]), "+f"(d[i+3])

template <> struct WG<8> {
    static DEV void mma(float* d, uint64_t a, uint64_t b) {
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n8k16.f32.bf16.bf16 {%0, %1, %2, %3}, %4, %5, p, 1, 1, 0, 0;\n}\n"
            : R4(0) : "l"(a), "l"(b));
    }
};
template <> struct WG<16> {
    static DEV void mma(float* d, uint64_t a, uint64_t b) {
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7}, %8, %9, p, 1, 1, 0, 0;\n}\n"
            : R4(0), R4(4) : "l"(a), "l"(b));
    }
};
template <> struct WG<24> {
    static DEV void mma(float* d, uint64_t a, uint64_t b) {
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n24k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11}, %12, %13, p, 1, 1, 0, 0;\n}\n"
            : R4(0), R4(4), R4(8) : "l"(a), "l"(b));
    }
};
template <> struct WG<32> {
    static DEV void mma(float* d, uint64_t a, uint64_t b) {
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
            : R4(0), R4(4), R4(8), R4(12) : "l"(a), "l"(b));
    }
};

template <> struct WG<64> {
    static DEV void mma(float* d, uint64_t a, uint64_t b) {
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31}, %32, %33, p, 1, 1, 0, 0;\n}\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]) : "l"(a), "l"(b));
    }
};
template <> struct WG<128> {
    static DEV void mma(float* d, uint64_t a, uint64_t b) {
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63}, %64, %65, p, 1, 1, 0, 0;\n}\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]) : "l"(a), "l"(b));
    }
};
template <> struct WG<256> {
    static DEV void mma(float* d, uint64_t a, uint64_t b) {
        asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
            "wgmma.mma_async.sync.aligned.m64n256k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15, %16, %17, %18, %19, %20, %21, %22, %23, %24, %25, %26, %27, %28, %29, %30, %31, %32, %33, %34, %35, %36, %37, %38, %39, %40, %41, %42, %43, %44, %45, %46, %47, %48, %49, %50, %51, %52, %53, %54, %55, %56, %57, %58, %59, %60, %61, %62, %63, %64, %65, %66, %67, %68, %69, %70, %71, %72, %73, %74, %75, %76, %77, %78, %79, %80, %81, %82, %83, %84, %85, %86, %87, %88, %89, %90, %91, %92, %93, %94, %95, %96, %97, %98, %99, %100, %101, %102, %103, %104, %105, %106, %107, %108, %109, %110, %111, %112, %113, %114, %115, %116, %117, %118, %119, %120, %121, %122, %123, %124, %125, %126, %127}, %128, %129, p, 1, 1, 0, 0;\n}\n"
            : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63]), "+f"(d[64]), "+f"(d[65]), "+f"(d[66]), "+f"(d[67]), "+f"(d[68]), "+f"(d[69]), "+f"(d[70]), "+f"(d[71]), "+f"(d[72]), "+f"(d[73]), "+f"(d[74]), "+f"(d[75]), "+f"(d[76]), "+f"(d[77]), "+f"(d[78]), "+f"(d[79]), "+f"(d[80]), "+f"(d[81]), "+f"(d[82]), "+f"(d[83]), "+f"(d[84]), "+f"(d[85]), "+f"(d[86]), "+f"(d[87]), "+f"(d[88]), "+f"(d[89]), "+f"(d[90]), "+f"(d[91]), "+f"(d[92]), "+f"(d[93]), "+f"(d[94]), "+f"(d[95]), "+f"(d[96]), "+f"(d[97]), "+f"(d[98]), "+f"(d[99]), "+f"(d[100]), "+f"(d[101]), "+f"(d[102]), "+f"(d[103]), "+f"(d[104]), "+f"(d[105]), "+f"(d[106]), "+f"(d[107]), "+f"(d[108]), "+f"(d[109]), "+f"(d[110]), "+f"(d[111]), "+f"(d[112]), "+f"(d[113]), "+f"(d[114]), "+f"(d[115]), "+f"(d[116]), "+f"(d[117]), "+f"(d[118]), "+f"(d[119]), "+f"(d[120]), "+f"(d[121]), "+f"(d[122]), "+f"(d[123]), "+f"(d[124]), "+f"(d[125]), "+f"(d[126]), "+f"(d[127]) : "l"(a), "l"(b));
    }
};

struct GMaps { CUtensorMap w, x; };

// 128 rows x 64 K per unit; units (row block, k chunk) rb-major; CTA c takes [U c / G, U (c+1) / G).
template <int TN, int S, bool NOMMA>
__global__ void __launch_bounds__(288, 1)
wgemm_kernel(const __grid_constant__ GMaps maps, float* __restrict__ out0, float* __restrict__ out1,
             int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, const unsigned char* __restrict__ wpk) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    constexpr int ABYTES = 128 * 128;                  // 16 KB
    constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
    constexpr int STG = ABYTES + BBYTES;
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    uint64_t* full = (uint64_t*)(smem + S * STG);
    uint64_t* empty = full + S;
    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int KC = K / 64, RB = N / 128;
    const int U = RB * KC;
    const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
    const int nu = u1 - u0;
    if (tid == 0) {
        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (warp == 8) {
        // producer
        if (lane == 0) {
            const int npre = nu < S ? nu : S;
            for (int i = 0; i < npre; i++) {
                const int u = u0 + i, rb = u / KC, kc = u - rb * KC;
                const uint32_t fb = smem_u32(&full[i]);
                mbar_expect_tx(fb, ABYTES + TN * 128);
                if (wpk) bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)u * ABYTES, ABYTES, fb);
                else tma_2d(smem_u32(smem + i * STG), &maps.w, kc * 64, rb * 128, fb);
            }
            PDL_WAIT();
            PDL_TRIGGER();
            for (int i = 0; i < npre; i++) {
                const int u = u0 + i, rb = u / KC, kc = u - rb * KC;
                tma_2d(smem_u32(smem + i * STG + ABYTES), &maps.x, kc * 64, 0, smem_u32(&full[i]));
            }
            for (int i = npre; i < nu; i++) {
                const int slot = i % S;
                mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
                const int u = u0 + i, rb = u / KC, kc = u - rb * KC;
                const uint32_t fb = smem_u32(&full[slot]);
                mbar_expect_tx(fb, ABYTES + TN * 128);
                if (wpk) bulk_g2s(smem_u32(smem + slot * STG), wpk + (size_t)u * ABYTES, ABYTES, fb);
                else tma_2d(smem_u32(smem + slot * STG), &maps.w, kc * 64, rb * 128, fb);
                tma_2d(smem_u32(smem + slot * STG + ABYTES), &maps.x, kc * 64, 0, fb);
            }
        }
        return;
    }
    PDL_WAIT();
    for (int i = blockIdx.x * 256 + tid; i < zn4; i += gridDim.x * 256) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];
    #pragma unroll
    for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    auto flush = [&](int rb) {
        const int row = rb * 128 + wg * 64 + wi * 16 + (lane >> 2);
        #pragma unroll
        for (int j = 0; j < TN / 8; j++) {
            const int col = j * 8 + (lane & 3) * 2;
            #pragma unroll
            for (int h = 0; h < 2; h++) {
                const int rr = row + h * 8;
                float* o; int ld, r2;
                if (rr < N0) { o = out0; ld = N0; r2 = rr; } else { o = out1; ld = N1; r2 = (rr - N0) % N1; }
                if (col < T) red_add(o + (size_t)col * ld + r2, d[j * 4 + h * 2]);
                if (col + 1 < T) red_add(o + (size_t)(col + 1) * ld + r2, d[j * 4 + h * 2 + 1]);
            }
        }
        #pragma unroll
        for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    };
    int i = 0;
    for (int u = u0; u < u1;) {
        const int rb = u / KC;
        const int seg_end = min(u1, (rb + 1) * KC);
        const int i0 = i;
        for (; u < seg_end; ++u, ++i) {
            const int slot = i % S;
            mbar_wait(smem_u32(&full[slot]), (i / S) & 1);
            const uint32_t a0 = smem_u32(smem + slot * STG) + wg * 64 * 128;
            const uint32_t b0 = smem_u32(smem + slot * STG + ABYTES);
            wg_fence();
            if (!NOMMA) {
                #pragma unroll
                for (int k = 0; k < 4; k++) WG<TN>::mma(d, make_desc(a0 + k * 32), make_desc(b0 + k * 32));
            }
            wg_commit();
            wg_wait<1>();
            if (i > i0 && (tid & 127) == 0) mbar_arrive(smem_u32(&empty[(i - 1) % S]));
        }
        wg_wait<0>();
        if ((tid & 127) == 0) mbar_arrive(smem_u32(&empty[(i - 1) % S]));
        flush(rb);
    }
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
static void make_map(CUtensorMap* m, const void* base, int rows, int cols, int box_rows) {
    cuuint64_t dims[2] = {(cuuint64_t)cols, (cuuint64_t)rows};
    cuuint64_t strides[1] = {(cuuint64_t)cols * 2};
    cuuint32_t box[2] = {64, (cuuint32_t)box_rows};
    cuuint32_t estr[2] = {1, 1};
    CUresult r = get_encode()(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, const_cast<void*>(base), dims, strides, box, estr,
                              CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                              CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled failed ", (int)r);
}
template <int TN, int S, bool NOMMA>
static void launch(const GMaps& M, torch::Tensor& out0, torch::Tensor& out1, int T, int N, int K, int N0, int N1, float4* zp, int zn4, int grid, const unsigned char* wpk) {
    constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 2 * S * 8 + 1024;
    auto k = wgemm_kernel<TN, S, NOMMA>;
    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(grid); cfg.blockDim = dim3(288); cfg.dynamicSmemBytes = sm; cfg.stream = at::cuda::getCurrentCUDAStream();
    cudaLaunchAttribute attr[1];
    attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
    attr[0].val.programmaticStreamSerializationAllowed = 1;
    cfg.attrs = attr; cfg.numAttrs = 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, k, M, out0.data_ptr<float>(), out1.data_ptr<float>(), T, N, K, N0, N1, zp, zn4, wpk);
    TORCH_CHECK(e == cudaSuccess, "wgemm launch: ", cudaGetErrorString(e));
}
void wgemm(torch::Tensor w, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N0, int64_t N1, int64_t stages, int64_t grid, torch::Tensor wpk_t) {
    const unsigned char* wpk = wpk_t.numel() ? (const unsigned char*)wpk_t.data_ptr() : nullptr;
    bool nomma = grid < 0; if (grid < 0) grid = -grid;
    int N = w.size(0), K = w.size(1), T = x.size(0);
    int TN = T <= 8 ? 8 : T <= 16 ? 16 : T <= 24 ? 24 : T <= 32 ? 32 : T <= 64 ? 64 : T <= 128 ? 128 : 256;
    GMaps M;
    make_map(&M.w, w.data_ptr(), N, K, 128);
    make_map(&M.x, x.data_ptr(), T, K, TN);
    float4* zp = nullptr; int zn4 = 0;
    #define L(TNV, SV) (nomma ? launch<TNV, SV, true>(M, out0, out1, T, N, K, (int)N0, (int)N1, zp, zn4, (int)grid, wpk) : launch<TNV, SV, false>(M, out0, out1, T, N, K, (int)N0, (int)N1, zp, zn4, (int)grid, wpk))
    if (TN == 8) L(8, 6); else if (TN == 16) L(16, 6); else if (TN == 24) L(24, 6); else if (TN == 32) L(32, 6);
    else if (TN == 64) L(64, 6); else if (TN == 128) L(128, 6); else L(256, 4);
}
"""
CPP = "void wgemm(torch::Tensor w, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N0, int64_t N1, int64_t stages, int64_t grid, torch::Tensor wpk);"

ext = load_inline("wgemm_dev6", cpp_sources=CPP, cuda_sources=SRC, functions=["wgemm"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-lineinfo"], verbose=False)

FLUSH = torch.ones(64 << 20, dtype=torch.float32, device="cuda")


def pack_tiles(w):
    """W [N, K] bf16 -> [N/128][K/64][128 rows][64 k] with the 128B swizzle applied (smem image)."""
    N, K = w.shape
    t = w.view(N // 128, 128, K // 64, 8, 8)            # [rb][row][kc][chunk][8]
    row = torch.arange(128, device=w.device)
    chunk = torch.arange(8, device=w.device)
    phys = chunk[None, :] ^ (row[:, None] % 8)           # [row][logical chunk] -> physical chunk
    out = torch.empty_like(t)
    # out[rb, row, kc, phys[row, c]] = t[rb, row, kc, c]
    idx = phys[None, :, None, :, None].expand(N // 128, 128, K // 64, 8, 8)
    out.scatter_(3, idx, t)
    return out.permute(0, 2, 1, 3, 4).contiguous()       # [rb][kc][row][chunk][8]


def bench(fn, reps=30):
    g = torch.cuda.CUDAGraph()
    s = torch.cuda.Stream()
    s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn()
    torch.cuda.current_stream().wait_stream(s)
    torch.cuda.synchronize()
    with torch.cuda.graph(g):
        fn()
    ts = []
    st, en = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    for _ in range(reps):
        FLUSH.sum()
        st.record(); g.replay(); en.record()
        torch.cuda.synchronize()
        ts.append(st.elapsed_time(en) * 1000)
    ts.sort()
    return ts[len(ts) // 2]


def main():
    torch.manual_seed(0)
    shapes = [("qkv", 2304, 8192), ("o", 8192, 1024), ("pooler", 4608, 8192), ("unp8", 1024, 4096), ("unp", 8192, 4096)]
    stages = int(os.environ.get("STAGES", "6"))
    grid = int(os.environ.get("GRID", "132"))
    empty_g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(empty_g):
        torch.zeros(1, device="cuda").add_(1)
    Ts = [int(t) for t in os.environ.get("TS", "1,32,128,256").split(",")]
    only = os.environ.get("ONLY")
    for name, N, K in shapes:
        if only and name not in only.split(","):
            continue
        w = (torch.randn(N, K, device="cuda") / K ** 0.5).to(torch.bfloat16)
        wpk = pack_tiles(w) if os.environ.get("PACK", "1") == "1" else torch.empty(0, device="cuda")
        for T in Ts:
            x = torch.randn(T, K, device="cuda").to(torch.bfloat16)
            out = torch.zeros(T, N, device="cuda")
            ext.wgemm(w, x, out, out, N, 1, stages, grid, wpk)
            ref = x.float() @ w.float().t()
            err = ((out - ref).norm() / ref.norm()).item() if grid > 0 else 0.0
            t = bench(lambda: (out.zero_(), ext.wgemm(w, x, out, out, N, 1, stages, grid, wpk)))
            tz = bench(lambda: out.zero_())
            tm = bench(lambda: torch.mm(x, w.t()))
            mb = N * K * 2 / 1e6
            print(f"{name:7s} T={T:2d} err={err:.2e}  wgemm {t - tz:6.1f} us ({mb / (t - tz):.2f} TB/s)  cublas {tm:6.1f} us   [zero {tz:.1f}]")


if __name__ == "__main__":
    main()
