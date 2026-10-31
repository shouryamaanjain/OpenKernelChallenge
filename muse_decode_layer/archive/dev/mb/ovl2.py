"""Does integer ALU work on other warps overlap an in-flight wgmma stream on the same SM? (H100 = H200's SM)
WG0 streams wgmma m64n32k16 (RS: A from registers, or SS: A from shared memory), WG1 + WG2 run a decode-like
LOP3 / PRMT / IADD mix. Modes: 0 SS alone, 1 ALU alone, 2 SS + ALU, 3 RS alone, 4 RS + ALU. Per-warpgroup clock64
durations (max over CTAs) and event time; 132 CTAs, one per SM. The accumulators feed a sink (no DCE).
usage: python dev/mb/ovl.py"""
import os, fcntl, torch
from torch.utils.cpp_extension import load_inline
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
SRC = r"""
#include <cuda.h>
#include <cstdint>
#define DEV __device__ __forceinline__
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV uint64_t make_desc_k(uint32_t saddr) {
    uint64_t d = 0;
    d |= (uint64_t)((saddr >> 4) & 0x3FFF);
    d |= (uint64_t)1 << 16;
    d |= (uint64_t)(1024 >> 4) << 32;
    d |= (uint64_t)1 << 62;
    return d;
}
DEV void wg_fence() { asm volatile("wgmma.fence.sync.aligned;" ::: "memory"); }
DEV void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;" ::: "memory"); }
template <int N> DEV void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;" :: "n"(N) : "memory"); }
DEV void mma_rs(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, {%16,%17,%18,%19}, %20, p, 1, 1, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}
DEV void mma_ss(float* d, uint64_t da, uint64_t db) {
    asm volatile("{\n.reg .pred p;\nsetp.ne.b32 p, 1, 0;\n"
        "wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0, %1, %2, %3, %4, %5, %6, %7, %8, %9, %10, %11, %12, %13, %14, %15}, %16, %17, p, 1, 1, 0, 0;\n}\n"
        : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]) : "l"(da), "l"(db));
}
DEV uint32_t lop3(uint32_t a, uint32_t b, uint32_t c) { uint32_t r; asm volatile("lop3.b32 %0, %1, %2, %3, 0x96;" : "=r"(r) : "r"(a), "r"(b), "r"(c)); return r; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm volatile("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }

__global__ void __launch_bounds__(384, 1) ovl_kernel(int mode, int n_mma, int n_alu, unsigned long long* out, int* sink) {
    extern __shared__ __align__(1024) unsigned char smem_raw[];
    unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
    const int tid = threadIdx.x, wg = tid >> 7;
    for (int i = tid; i < 16384 / 4; i += 384) ((uint32_t*)smem)[i] = 0x3c003c00u ^ (i * 2654435761u & 0x00ff00ffu);
    __syncthreads();
    const bool do_mma = wg == 0 && (mode == 0 || mode == 2 || mode == 3 || mode == 4 || mode >= 5);
    const bool rs = mode == 3 || mode == 4;
    const bool do_alu = wg >= 1 && (mode == 1 || mode == 2 || mode == 4);
    float d[16];
    #pragma unroll
    for (int j = 0; j < 16; j++) d[j] = 0.f;
    uint32_t acc[8];
    #pragma unroll
    for (int j = 0; j < 8; j++) acc[j] = tid * 2654435761u + j * 40503u;
    unsigned long long t0 = clock64();
    if (do_mma) {
        const uint32_t sa = smem_u32(smem), sb = smem_u32(smem + 8192);
        const uint32_t a0 = 0x3c003c00u + tid, a1 = 0x3c003c01u, a2 = 0x3c013c00u, a3 = 0x3c003c02u;
        for (int it = 0; it < n_mma; it++) {
            wg_fence();
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                if (rs) mma_rs(d, a0, a1, a2, a3, make_desc_k(sb + k * 32));
                else mma_ss(d, make_desc_k(sa + k * 32), make_desc_k(sb + k * 32));
            }
            wg_commit();
            if (mode == 5) wg_wait<0>(); else if (mode == 6) wg_wait<2>(); else if (mode == 7) wg_wait<3>(); else wg_wait<1>();
        }
        wg_wait<0>();
    }
    if (do_alu) {
        for (int it = 0; it < n_alu; it++) {
            #pragma unroll
            for (int j = 0; j < 8; j++) {
                acc[j] = lop3(acc[j], acc[(j + 1) & 7], 0x5a5a5a5au);
                acc[j] = prmt(acc[j], acc[(j + 3) & 7], 0x5140u);
                acc[j] += 0x1234u;
            }
        }
    }
    unsigned long long t1 = clock64();
    if ((tid & 127) == 0) out[blockIdx.x * 3 + wg] = t1 - t0;
    float s = 0.f;
    #pragma unroll
    for (int j = 0; j < 16; j++) s += d[j];
    uint32_t u = 0;
    #pragma unroll
    for (int j = 0; j < 8; j++) u ^= acc[j];
    if (s == 1234.5f || u == 0x12345679u) sink[0] = 1;
}

void ovl(int64_t mode, int64_t n_mma, int64_t n_alu, torch::Tensor out, torch::Tensor sink) {
    const int sm = 16384 + 1024;
    cudaFuncSetAttribute(ovl_kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, sm);
    ovl_kernel<<<132, 384, sm, at::cuda::getCurrentCUDAStream()>>>((int)mode, (int)n_mma, (int)n_alu,
        (unsigned long long*)out.data_ptr<int64_t>(), sink.data_ptr<int>());
}
"""
CPP = "#include <torch/extension.h>\nvoid ovl(int64_t mode, int64_t n_mma, int64_t n_alu, torch::Tensor out, torch::Tensor sink);\n"
ext = load_inline("ovl_mb2", cpp_sources=CPP, cuda_sources="#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n" + SRC,
                  functions=["ovl"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
print("compiled", flush=True)
dev = "cuda"
out = torch.zeros(132 * 3, dtype=torch.int64, device=dev); sink = torch.zeros(1, dtype=torch.int32, device=dev)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
N_MMA, N_ALU = 3000, 8000
for _ in range(2):
    ext.ovl(2, N_MMA, N_ALU, out, sink)
torch.cuda.synchronize()
names = {0: "SS wait1", 5: "SS wait0", 6: "SS wait2", 7: "SS wait3"}
for mode in (5, 0, 6, 7):
    ts = []
    for _ in range(5):
        out.zero_()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); ext.ovl(mode, N_MMA, N_ALU, out, sink); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    o = out.view(132, 3).cpu()
    print(f"mode {mode} {names[mode]:10s}: event {min(ts):8.1f} us | WG0 (MMA) max {int(o[:, 0].max()):8d} clk | WG1/2 (ALU) max {int(o[:, 1:].max()):8d} clk", flush=True)
