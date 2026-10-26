# Does an 8 MB evict_last-stored buffer survive a 100+ MB evict_first TMA stream in L2? Read time after the stream.
import sys, torch, statistics
sys.path.insert(0, "/work/harness")
from torch.utils.cpp_extension import load_inline
from run import flush_l2
src = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ unsigned long long g_t[132][2];
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
// write the buffer: mode 0 plain st, 1 st evict_last, 2 st evict_first
__global__ void kwrite(float4* p, long n4, int mode) {
    uint64_t pol;
    if (mode == 1) asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
    else asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
    for (long i = blockIdx.x * (long)blockDim.x + threadIdx.x; i < n4; i += (long)gridDim.x * blockDim.x) {
        float4 v = make_float4(1.f, 2.f, 3.f, (float)i);
        if (mode == 0) p[i] = v;
        else asm volatile("st.global.L2::cache_hint.v4.f32 [%0], {%1, %2, %3, %4}, %5;" :: "l"(p + i), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "l"(pol) : "memory");
    }
}
// stream: TMA bulk loads with evict_first of a big buffer (like weight streams), 8 x 16 KB slots per CTA
__global__ void kstream(const char* __restrict__ p, long bpc, int hint) {
    extern __shared__ __align__(128) unsigned char sm[];
    __shared__ __align__(8) uint64_t bar[8];
    const char* base = p + (size_t)blockIdx.x * bpc;
    const int n = (int)(bpc / 16384);
    if (threadIdx.x == 0) {
        uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
        for (int i = 0; i < 8; i++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(su(&bar[i])));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < n; i++) {
            const int s = i & 7;
            if (i >= 8) { const uint32_t ph = ((i >> 3) - 1) & 1;
                asm volatile("{\n.reg .pred P;\nW: mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra W;\n}\n" :: "r"(su(&bar[s])), "r"(ph) : "memory"); }
            asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(su(&bar[s])), "r"(16384) : "memory");
            if (hint) asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
                         :: "r"(su(sm + s * 16384)), "l"(base + (size_t)i * 16384), "r"(16384), "r"(su(&bar[s])), "l"(pol) : "memory");
            else asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(su(sm + s * 16384)), "l"(base + (size_t)i * 16384), "r"(16384), "r"(su(&bar[s])) : "memory");
        }
        for (int i = (n > 8 ? n - 8 : 0); i < n; i++) { const int s = i & 7; const uint32_t ph = (i >> 3) & 1;
            asm volatile("{\n.reg .pred P;\nW2: mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra W2;\n}\n" :: "r"(su(&bar[s])), "r"(ph) : "memory"); }
    }
    __syncthreads();
}
__global__ void kread_tma(const char* __restrict__ p, long bpc) {
    extern __shared__ __align__(128) unsigned char sm[];
    __shared__ __align__(8) uint64_t bar[8];
    unsigned long long t0 = gt();
    const char* base = p + (size_t)blockIdx.x * bpc;
    const int n = (int)(bpc / 16384);
    if (threadIdx.x == 0) {
        for (int i = 0; i < 8; i++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(su(&bar[i])));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        for (int i = 0; i < n; i++) {
            const int s = i & 7;
            if (i >= 8) { const uint32_t ph = ((i >> 3) - 1) & 1;
                asm volatile("{\n.reg .pred P;\nW: mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra W;\n}\n" :: "r"(su(&bar[s])), "r"(ph) : "memory"); }
            asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(su(&bar[s])), "r"(16384) : "memory");
            asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                         :: "r"(su(sm + s * 16384)), "l"(base + (size_t)i * 16384), "r"(16384), "r"(su(&bar[s])) : "memory");
        }
        for (int i = (n > 8 ? n - 8 : 0); i < n; i++) { const int s = i & 7; const uint32_t ph = (i >> 3) & 1;
            asm volatile("{\n.reg .pred P;\nW2: mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra W2;\n}\n" :: "r"(su(&bar[s])), "r"(ph) : "memory"); }
    }
    __syncthreads();
    if (threadIdx.x == 0) { g_t[blockIdx.x][0] = t0; g_t[blockIdx.x][1] = gt(); }
}
__global__ void kread(const float4* __restrict__ p, long n4pc, float* out) {
    unsigned long long t0 = gt();
    const float4* base = p + (size_t)blockIdx.x * n4pc;
    float acc = 0.f;
    #pragma unroll 4
    for (long i = threadIdx.x; i < n4pc; i += blockDim.x) { float4 v = __ldcg(base + i); acc += v.x + v.w; }
    if (acc == 1.2345f) out[0] = acc;
    __syncthreads();
    if (threadIdx.x == 0) { g_t[blockIdx.x][0] = t0; g_t[blockIdx.x][1] = gt(); }
}
void run_write(torch::Tensor p, int64_t mode) { kwrite<<<264, 512, 0, at::cuda::getCurrentCUDAStream()>>>((float4*)p.data_ptr(), p.numel() / 4, (int)mode); }
void run_stream(torch::Tensor p, long bpc, int64_t hint) {
    cudaFuncSetAttribute(kstream, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * 16384);
    kstream<<<132, 32, 8 * 16384, at::cuda::getCurrentCUDAStream()>>>((const char*)p.data_ptr(), bpc, (int)hint);
}
void set_apw(torch::Tensor w, int64_t on) {
    int v = 0; cudaDeviceGetAttribute(&v, cudaDevAttrMaxAccessPolicyWindowSize, 0);
    cudaStreamAttrValue a; memset(&a, 0, sizeof(a));
    if (on) { a.accessPolicyWindow.base_ptr = w.data_ptr(); a.accessPolicyWindow.num_bytes = std::min((size_t)w.numel() * w.element_size(), (size_t)v);
              a.accessPolicyWindow.hitRatio = 1.0f; a.accessPolicyWindow.hitProp = cudaAccessPropertyStreaming; a.accessPolicyWindow.missProp = cudaAccessPropertyStreaming; }
    else { a.accessPolicyWindow.hitProp = cudaAccessPropertyNormal; a.accessPolicyWindow.missProp = cudaAccessPropertyNormal; }
    cudaError_t e = cudaStreamSetAttribute(at::cuda::getCurrentCUDAStream(), cudaStreamAttributeAccessPolicyWindow, &a);
    static int once = 0; if (!once++) printf("max window %d, set: %s\n", v, cudaGetErrorString(e));
}
void run_read_tma(torch::Tensor p) {
    cudaFuncSetAttribute(kread_tma, cudaFuncAttributeMaxDynamicSharedMemorySize, 8 * 16384);
    kread_tma<<<132, 32, 8 * 16384, at::cuda::getCurrentCUDAStream()>>>((const char*)p.data_ptr(), p.numel() * 4 / 132 / 16384 * 16384);
}
void run_read(torch::Tensor p, torch::Tensor out) { kread<<<132, 512, 0, at::cuda::getCurrentCUDAStream()>>>((const float4*)p.data_ptr(), p.numel() / 4 / 132, out.data_ptr<float>()); }
torch::Tensor times() { auto o = torch::empty({132 * 2}, torch::dtype(torch::kInt64)); cudaMemcpyFromSymbol(o.data_ptr<int64_t>(), g_t, sizeof(unsigned long long) * 264); return o; }
"""
ext = load_inline("l2keep3", cpp_sources="void run_write(torch::Tensor p, int64_t mode); void run_stream(torch::Tensor p, long bpc, int64_t hint); void set_apw(torch::Tensor w, int64_t on); void run_read(torch::Tensor p, torch::Tensor out); void run_read_tma(torch::Tensor p); torch::Tensor times();",
                  cuda_sources=src, functions=["run_write", "run_stream", "run_read", "run_read_tma", "times", "set_apw"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(1, device="cuda")
def span():
    t = ext.times().view(132, 2).double(); return ((t[:, 1].max() - t[:, 0].min()) / 1e3).item()
buf = torch.zeros(24 * 1024 * 1024 // 4 // (132 * 4096) * (132 * 4096), device="cuda")     # ~24 MB
big = torch.randint(0, 255, (132 * 16384 * 64,), dtype=torch.uint8, device="cuda")   # 138 MB stream

big = big[: (138 * 1024 * 1024 // 132 // 16384 * 16384) * 132]
bpc = big.numel() // 132
for name, hint, apw, graph in (("normal stream", 0, 0, 0), ("evict_first stream", 1, 0, 0), ("normal + APW", 0, 1, 0), ("normal + APW graph", 0, 1, 1), ("normal graph", 0, 0, 1)):
    ts = []
    g = None
    if graph:
        s_ = torch.cuda.Stream()
        with torch.cuda.stream(s_):
            if apw: ext.set_apw(big, 1)
            ext.run_stream(big, bpc, hint)
            if apw: ext.set_apw(big, 0)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            if apw: ext.set_apw(big, 1)
            ext.run_stream(big, bpc, hint)
            if apw: ext.set_apw(big, 0)
    for r in range(5):
        flush_l2(); torch.cuda.synchronize()
        ext.run_write(buf, 0)
        if g is not None: g.replay()
        else:
            if apw: ext.set_apw(big, 1)
            ext.run_stream(big, bpc, hint)
            if apw: ext.set_apw(big, 0)
        torch.cuda.synchronize()
        ext.run_read_tma(buf); torch.cuda.synchronize(); ts.append(span())
    print(f"{name:22s}: TMA read of the 24 MB written before the 138 MB stream: {statistics.median(ts):5.2f} us", flush=True)
flush_l2(); torch.cuda.synchronize(); ext.run_read_tma(buf); torch.cuda.synchronize(); print(f"cold {span():5.2f}")
