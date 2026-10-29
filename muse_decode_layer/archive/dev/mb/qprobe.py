# Global memory queue probe: stream bandwidth vs TMA bytes in flight per SM, and during the stream the latency of
# (a) a flag (idle SM stores at SET_US, idle SM polls), (b) dependent L2-hit / DRAM loads (pointer chase on an idle SM),
# (c) a grid barrier among the streaming CTAs (warp 1 of each: red.add + acquire poll at BAR_US after its start).
# 130 streaming CTAs (TMA ring, NSLOT x SLOT bytes issued-not-landed), CTA 130 = setter, CTA 131 = observer.
# QP_SRC / qp_run() are also embedded in H200 probe submissions (dev/make_qprobe.py).
import torch
from torch.utils.cpp_extension import load_inline

QP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ unsigned long long qp_t0[132], qp_t1[132], qp_arr[132], qp_bar[132], qp_set, qp_obs, qp_c1, qp_c2;
__device__ int qp_flag, qp_cnt;
__device__ __forceinline__ unsigned long long qgt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ unsigned long long qgtd(long long d) { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t) : "l"(d) : "memory"); return t; }
__device__ __forceinline__ uint32_t qsu(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int qld_acq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ long long qld_cg(const long long* p) { long long v; asm volatile("ld.global.cg.b64 %0, [%1];" : "=l"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ void qwait(uint32_t bar, uint32_t ph) {
    asm volatile("{\n.reg .pred P;\nW_%=: mbarrier.try_wait.parity.shared.b64 P, [%0], %1;\n@!P bra W_%=;\n}\n" :: "r"(bar), "r"(ph) : "memory");
}
__global__ void __launch_bounds__(64, 1) qp_kern(const char* __restrict__ p, long bpc, int nslot, int slot, int set_us,
                                                 int bar_us, const long long* __restrict__ chase, int nchase, int nstream) {
    extern __shared__ __align__(1024) unsigned char sm[];
    __shared__ __align__(8) uint64_t bar[32];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (threadIdx.x == 0) {
        for (int i = 0; i < 32; i++) asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(qsu(&bar[i])));
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    if (blockIdx.x < 130) {
        if (blockIdx.x >= nstream) { if (threadIdx.x == 0) { qp_t0[blockIdx.x] = 0; qp_t1[blockIdx.x] = 0; qp_arr[blockIdx.x] = 0; qp_bar[blockIdx.x] = 0; } return; }
        if (warp == 0 && lane == 0) {
            const unsigned long long t0 = qgt();
            qp_t0[blockIdx.x] = t0;
            const char* base = p + (size_t)blockIdx.x * bpc;
            const int n = (int)(bpc / slot);
            for (int i = 0; i < n; i++) {
                const int s = i % nslot;
                if (i >= nslot) qwait(qsu(&bar[s]), ((i / nslot) - 1) & 1);
                asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(qsu(&bar[s])), "r"(slot) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(qsu(sm + s * slot)), "l"(base + (size_t)i * slot), "r"(slot), "r"(qsu(&bar[s])) : "memory");
            }
            for (int i = (n > nslot ? n - nslot : 0); i < n; i++) qwait(qsu(&bar[i % nslot]), (i / nslot) & 1);
            qp_t1[blockIdx.x] = qgt();
        } else if (warp == 1 && lane == 0 && bar_us > 0) {
            const unsigned long long t0 = qgt();
            while (qgt() - t0 < (unsigned long long)bar_us * 1000ull) { }
            qp_arr[blockIdx.x] = qgt();
            asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(&qp_cnt) : "memory");
            while (qld_acq(&qp_cnt) < nstream) { }
            qp_bar[blockIdx.x] = qgt();
        }
    } else if (blockIdx.x == 130 && threadIdx.x == 0) {
        const unsigned long long t0 = qgt();
        while (qgt() - t0 < (unsigned long long)set_us * 1000ull) { }
        qp_set = qgt();
        asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(&qp_flag), "r"(1) : "memory");
    } else if (blockIdx.x == 131 && threadIdx.x == 0) {
        while (qld_acq(&qp_flag) == 0) { }
        const unsigned long long t1 = qgt();
        qp_obs = t1;
        long long q = 0;   // first pass: lines not touched since the stream began (DRAM / evicted)
        for (int i = 0; i < nchase; i++) q = qld_cg(chase + q);
        const unsigned long long t2 = qgtd(q);
        q = (long long)(t2 & 0);   // second pass: the same lines, now in L2
        for (int i = 0; i < nchase; i++) q = qld_cg(chase + q);
        const unsigned long long t3 = qgtd(q);
        qp_c1 = t2 - t1 + (q == 12345678 ? 1 : 0);
        qp_c2 = t3 - t2;
    }
}
void qp_run(torch::Tensor buf, int64_t bpc, int64_t nslot, int64_t slot, int64_t set_us, int64_t bar_us,
            torch::Tensor chase, int64_t nchase, int64_t nstream) {
    int z = 0; auto st = at::cuda::getCurrentCUDAStream();
    cudaMemcpyToSymbolAsync(qp_flag, &z, 4, 0, cudaMemcpyHostToDevice, st);
    cudaMemcpyToSymbolAsync(qp_cnt, &z, 4, 0, cudaMemcpyHostToDevice, st);
    const int smem = (int)(nslot * slot);
    cudaFuncSetAttribute(qp_kern, cudaFuncAttributeMaxDynamicSharedMemorySize, 225 * 1024);
    qp_kern<<<132, 64, smem, st>>>((const char*)buf.data_ptr(), bpc, (int)nslot, (int)slot, (int)set_us, (int)bar_us,
                                   (const long long*)chase.data_ptr(), (int)nchase, (int)nstream);
    { cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "launch ", cudaGetErrorString(e), " smem ", smem); }
}
std::vector<double> qp_res(int64_t nstream) {
    unsigned long long a[132], b[132], ar[132], br[132], s, o, c1, c2;
    cudaMemcpyFromSymbol(a, qp_t0, sizeof(a)); cudaMemcpyFromSymbol(b, qp_t1, sizeof(b));
    cudaMemcpyFromSymbol(ar, qp_arr, sizeof(ar)); cudaMemcpyFromSymbol(br, qp_bar, sizeof(br));
    cudaMemcpyFromSymbol(&s, qp_set, 8); cudaMemcpyFromSymbol(&o, qp_obs, 8);
    cudaMemcpyFromSymbol(&c1, qp_c1, 8); cudaMemcpyFromSymbol(&c2, qp_c2, 8);
    unsigned long long mn = a[0], mx = b[0], amx = ar[0], bmn = br[0], bmx = br[0];
    for (int i = 0; i < nstream; i++) {
        if (a[i] < mn) mn = a[i]; if (b[i] > mx) mx = b[i];
        if (ar[i] > amx) amx = ar[i]; if (br[i] < bmn) bmn = br[i]; if (br[i] > bmx) bmx = br[i];
    }
    return {(double)(mx - mn) / 1000.0, (double)((long long)(o - s)) / 1000.0, (double)c1 / 1000.0, (double)c2 / 1000.0,
            (double)((long long)(bmn - amx)) / 1000.0, (double)((long long)(bmx - amx)) / 1000.0, (double)((long long)(amx - mn)) / 1000.0};
}
"""
QP_CPP = ("void qp_run(torch::Tensor buf, int64_t bpc, int64_t nslot, int64_t slot, int64_t set_us, int64_t bar_us, "
          "torch::Tensor chase, int64_t nchase, int64_t nstream); std::vector<double> qp_res(int64_t nstream);")


def qp_main(log=print, name="qprobe_mb"):
    m = load_inline(name, cpp_sources=QP_CPP, cuda_sources=QP_SRC, functions=["qp_run", "qp_res"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    bpc = 4 << 20
    buf = torch.empty(130 * bpc + (1 << 20), dtype=torch.uint8, device="cuda")
    buf.fill_(1)
    nchase = 16
    # chase[i * 64] = (i + 1) * 64 (in long long units: 512 B apart), random order not needed (dependent anyway)
    chase = torch.zeros(nchase * 64 + 64, dtype=torch.int64, device="cuda")
    chase[torch.arange(nchase, device="cuda") * 64] = (torch.arange(nchase, device="cuda") + 1) * 64
    torch.cuda.synchronize()
    # warm-up / idle reference (no stream): nslot 1 x 4 KB on a tiny per-CTA range
    cfgs = [(130, 8192, n) for n in (1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 12, 16, 24)] + \
           [(130, 36864, n) for n in (1, 2, 3, 4, 6)] + [(66, 8192, n) for n in (2, 4, 6, 8, 10, 12, 16)]
    for nst, slot, ns in cfgs:
        out = []
        for rep in range(5):
            m.qp_run(buf, bpc - bpc % slot, ns, slot, 25, 40, chase, nchase, nst)
            torch.cuda.synchronize()
            out.append(m.qp_res(nst))
        med = lambda k: sorted(o[k] for o in out)[2]
        span = med(0)
        gbs = nst * (bpc - bpc % slot) / (span * 1e-6) / 1e12
        log("QP %3d SMs slot %5d x %2d = %3d KB/SM (%5.1f MB): %.2f TB/s | flag %.2f us (min %.2f max %.2f) | dep ld "
            "1st %.3f 2nd %.3f us | grid barrier first %.2f last %.2f us"
            % (nst, slot, ns, slot * ns // 1024, nst * slot * ns / 1e6, gbs, med(1), min(o[1] for o in out),
               max(o[1] for o in out), med(2) / nchase, med(3) / nchase, med(4), med(5)))
    del buf


if __name__ == "__main__":
    qp_main()
