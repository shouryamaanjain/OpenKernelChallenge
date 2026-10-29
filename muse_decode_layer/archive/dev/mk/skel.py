# No-bubble premise test: a persistent kernel streams each CTA's per-phase weight tiles back to back (TMA ring,
# issued-not-landed bytes capped at CAP) while consumer warps process them with a calibrated busy loop and wait,
# before each phase's first tile, until every CTA has finished the previous phase (grid counter or per-CTA flags).
# Phases / bytes per CTA follow the T = 1 layer (qkv 12-bit, attention, o-proj, router + pooler, MoE W13 / W2,
# unpooler). Reports the kernel span vs bytes / BW and per-phase completion times.
# usage: python skel.py
import sys, torch
from torch.utils.cpp_extension import load_inline

SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
#define NPH 12
__device__ unsigned long long sk_t0[132], sk_ph[132][NPH], sk_end[132];
__device__ __forceinline__ unsigned long long gt() { unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ uint32_t su(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ int ld_acq(const int* p) { int v; asm volatile("ld.acquire.gpu.global.b32 %0, [%1];" : "=r"(v) : "l"(p) : "memory"); return v; }
__device__ __forceinline__ bool try_par(uint32_t bar, uint32_t ph) {
    uint32_t ok; asm volatile("{\n.reg .pred P;\nmbarrier.try_wait.parity.shared.b64 P, [%1], %2;\nselp.u32 %0, 1, 0, P;\n}\n" : "=r"(ok) : "r"(bar), "r"(ph) : "memory"); return ok;
}
__device__ __forceinline__ void wait_par(uint32_t bar, uint32_t ph) { while (!try_par(bar, ph)) { } }
struct P {
    const char* w; int nslot; int slot; int cap;   // ring slots, slot bytes, max slots issued-not-landed
    const int* ntile;     // [132][NPH] tiles per phase per CTA
    int spin;             // consumer busy-loop iterations per tile
    int* cnt;             // [NPH] grid counters (mode 0) / [NPH][132] flags (mode 1)
    int mode;
    int gen;              // call generation (flags hold gen)
    int ncw;              // active consumer warps (1..8)
    int nph;              // phases taking part (stream-only reference: 1)
    long cta_bytes;       // stride between CTAs' weight regions
};
__global__ void __launch_bounds__(288, 1) skel(P p) {
    extern __shared__ __align__(1024) unsigned char sm[];
    __shared__ __align__(8) uint64_t full[32], empty[32];
    __shared__ int nt[NPH];
    const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31, cta = blockIdx.x;
    if (threadIdx.x < NPH) nt[threadIdx.x] = p.ntile[cta * NPH + threadIdx.x];
    if (threadIdx.x == 0) {
        for (int i = 0; i < 32; i++) {
            asm volatile("mbarrier.init.shared.b64 [%0], 1;" :: "r"(su(&full[i])));
            asm volatile("mbarrier.init.shared.b64 [%0], %1;" :: "r"(su(&empty[i])), "r"(p.ncw));
        }
        asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
        sk_t0[cta] = gt();
    }
    __syncthreads();
    int total = 0;
    for (int i = 0; i < NPH; i++) total += nt[i];
    if (warp == 8) {   // producer
        if (lane == 0) {
            const char* base = p.w + (size_t)cta * p.cta_bytes;
            for (int i = 0; i < total; i++) {
                const int s = i % p.nslot;
                if (i >= p.nslot) wait_par(su(&empty[s]), ((i / p.nslot) - 1) & 1);   // slot free
                if (p.cap > 0 && i >= p.cap) wait_par(su(&full[(i - p.cap) % p.nslot]), ((i - p.cap) / p.nslot) & 1);   // cap
                asm volatile("mbarrier.arrive.expect_tx.shared.b64 _, [%0], %1;" :: "r"(su(&full[s])), "r"(p.slot) : "memory");
                asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                             :: "r"(su(sm + s * p.slot)), "l"(base + (size_t)i * p.slot), "r"(p.slot), "r"(su(&full[s])) : "memory");
            }
        }
        return;
    }
    // consumers: ncw warps, each processes every tile
    if (warp >= p.ncw) return;
    int i = 0;
    float acc = 0.f;
    for (int ph = 0; ph < p.nph; ph++) {
        if (nt[ph] == 0 && ph > 0) {
            // still take part in the phase barrier below
        }
        if (ph > 0) {   // wait: every CTA finished phase ph - 1
            if (p.mode == 0) {
                if (threadIdx.x == 0) while (ld_acq(p.cnt + (ph - 1)) < 132 * p.gen) { }
            } else if (p.mode >= 2) {   // split counters: NS = mode * 4 counters per phase (each on its own 128 B line)
                const int ns = p.mode * 4;
                if (warp == 0) {
                    int* base = p.cnt + NPH + NPH * 132 + (ph - 1) * 32 * 32;
                    while (true) {
                        int v = lane < ns ? ld_acq(base + lane * 32) : 0;
                        for (int o = 16; o; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
                        if (v >= 132 * p.gen) break;
                    }
                }
            } else {
                if (warp == 0) {
                    for (int c = lane; c < 132; c += 32) while (ld_acq(p.cnt + NPH + (ph - 1) * 132 + c) < p.gen) { }
                }
            }
            asm volatile("bar.sync 1, %0;" :: "r"(p.ncw * 32) : "memory");
        }
        for (int k = 0; k < nt[ph]; k++, i++) {
            const int s = i % p.nslot;
            wait_par(su(&full[s]), (i / p.nslot) & 1);
            const float* t = (const float*)(sm + s * p.slot);
            float v = t[threadIdx.x];
            for (int r = 0; r < p.spin; r++) v = v * 1.0000001f + 0.5f;
            acc += v;
            __syncwarp();
            if (lane == 0) asm volatile("mbarrier.arrive.shared.b64 _, [%0];" :: "r"(su(&empty[s])) : "memory");
        }
        asm volatile("bar.sync 1, %0;" :: "r"(p.ncw * 32) : "memory");
        if (threadIdx.x == 0) {
            sk_ph[cta][ph] = gt();
            if (p.mode == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.cnt + ph) : "memory");
            else if (p.mode >= 2) asm volatile("red.release.gpu.global.add.s32 [%0], 1;" :: "l"(p.cnt + NPH + NPH * 132 + ph * 32 * 32 + (cta % (p.mode * 4)) * 32) : "memory");
            else asm volatile("st.release.gpu.global.b32 [%0], %1;" :: "l"(p.cnt + NPH + ph * 132 + cta), "r"(p.gen) : "memory");
        }
    }
    if (acc == 12345.f) sk_end[cta] = 1;
    if (threadIdx.x == 0) sk_end[cta] = gt();
}
void run(torch::Tensor w, torch::Tensor ntile, torch::Tensor cnt, int64_t nslot, int64_t slot, int64_t cap, int64_t spin,
         int64_t mode, int64_t gen, int64_t cta_bytes, int64_t ncw, int64_t nph) {
    P p; p.ncw = (int)ncw; p.nph = (int)nph; p.w = (const char*)w.data_ptr(); p.nslot = nslot; p.slot = slot; p.cap = cap; p.ntile = ntile.data_ptr<int>();
    p.spin = spin; p.cnt = cnt.data_ptr<int>(); p.mode = mode; p.gen = gen; p.cta_bytes = cta_bytes;
    const int smem = (int)(nslot * slot);
    cudaFuncSetAttribute(skel, cudaFuncAttributeMaxDynamicSharedMemorySize, 225 * 1024);
    skel<<<132, 288, smem, at::cuda::getCurrentCUDAStream()>>>(p);
    cudaError_t e = cudaGetLastError(); TORCH_CHECK(e == cudaSuccess, "launch ", cudaGetErrorString(e));
}
std::vector<double> res() {
    unsigned long long t0[132], ph[132][NPH], en[132];
    cudaMemcpyFromSymbol(t0, sk_t0, sizeof(t0)); cudaMemcpyFromSymbol(ph, sk_ph, sizeof(ph)); cudaMemcpyFromSymbol(en, sk_end, sizeof(en));
    unsigned long long mn = t0[0], mx = 0;
    for (int c = 0; c < 132; c++) { if (t0[c] < mn) mn = t0[c]; if (en[c] > mx) mx = en[c]; }
    std::vector<double> out; out.push_back((mx - mn) / 1000.0);
    for (int k = 0; k < NPH; k++) { unsigned long long m = 0; for (int c = 0; c < 132; c++) if (ph[c][k] > m) m = ph[c][k]; out.push_back((m - mn) / 1000.0); }
    return out;
}
"""
CPP = ("void run(torch::Tensor w, torch::Tensor ntile, torch::Tensor cnt, int64_t nslot, int64_t slot, int64_t cap, "
       "int64_t spin, int64_t mode, int64_t gen, int64_t cta_bytes, int64_t ncw, int64_t nph); std::vector<double> res();")

# T = 1 layer, bytes per phase over 132 CTAs (MB): qkv 28.3 (12-bit), attn 0.5 (sliding KV), o 16.8, bnd (0),
# router 8.4, pooler 50.3, topk (0), W13 3 experts 56.6, W2 28.3, post (0), unpooler 6.3, bnd (0)
PH_MB = [28.3, 0.5, 16.8, 0.0, 8.4, 50.3, 0.0, 56.6, 28.3, 0.0, 6.3, 0.0]
PH_MB_V1 = [28.3, 0.5, 16.8, 0.0, 8.4, 50.3, 0.0, 151.0, 75.5, 0.0, 6.3, 0.0]   # T = 8: ~8 experts
NPH = len(PH_MB)


def skel_main(log=print, name="mk_skel", spins=(0, 80), caps=(3, 0), modes=(0, 2, 4), shapes=(("d1", None),),
               stream_cfgs=((16384, 12, 8, 0), (16384, 12, 8, 3), (16384, 12, 8, 4), (36864, 5, 8, 0))):
    import os
    if os.environ.get("SK_ONLY_STREAM"):
        spins, caps, modes = (), (), ()
    m = load_inline(name, cpp_sources=CPP, cuda_sources=SRC, functions=["run", "res"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    for sname, shp in shapes:
        slot = 16384
        nslot = 12
        tiles = [round(mb * 1e6 / 132 / slot) for mb in (PH_MB if shp is None else shp)]
        ntile = torch.tensor([tiles] * 132, dtype=torch.int32, device="cuda")
        per_cta = sum(tiles) * slot
        cta_bytes = per_cta + 65536
        w = torch.ones(132 * cta_bytes // 4, dtype=torch.float32, device="cuda")
        cnt = torch.zeros(NPH + NPH * 132 + NPH * 32 * 32, dtype=torch.int32, device="cuda")
        flush = torch.empty(64 << 20, dtype=torch.float32, device="cuda")
        tot_mb = 132 * per_cta / 1e6
        log(f"SK {sname} tiles per CTA {tiles} = {per_cta / 1024:.0f} KB/CTA, {tot_mb:.1f} MB total")
        gen = 0
        for mode in modes:
            for cap in caps:
                for spin in spins:
                    out = []
                    for rep in range(5):
                        cnt.zero_()
                        flush.sum()
                        m.run(w, ntile, cnt, nslot, slot, cap, spin, mode, 1, cta_bytes, 8, NPH)
                        torch.cuda.synchronize()
                        out.append(m.res())
                    out.sort(key=lambda o: o[0])
                    o = out[2]
                    log("SK " + sname + " mode %d cap %2d (%3d KB) spin %3d: span %.1f us (%.2f TB/s) | phase ends %s"
                        % (mode, cap, cap * slot // 1024, spin, o[0], tot_mb / o[0],
                           " ".join(f"{x:.1f}" for x in o[1:])))

    # stream-only reference: no phase waits (one phase holding every tile); sweep plumbing
    for slot_, nslot_, ncw, cap in stream_cfgs:
        tl = [round(mb * 1e6 / 132 / slot_) for mb in (PH_MB if shp is None else shp)]
        nt1 = torch.zeros((132, NPH), dtype=torch.int32, device="cuda")
        nt1[:, 0] = sum(tl)
        out = []
        for rep in range(5):
            cnt.zero_()
            flush.sum()
            m.run(w, nt1, cnt, nslot_, slot_, cap, 0, 0, 1, cta_bytes, ncw, 1)
            torch.cuda.synchronize()
            out.append(m.res())
        out.sort(key=lambda o: o[0])
        mb = 132 * sum(tl) * slot_ / 1e6
        log("SK stream-only slot %5d x %2d ncw %d cap %d: span %.1f us (%.2f TB/s)" % (slot_, nslot_, ncw, cap, out[2][0], mb / out[2][0]))

if __name__ == "__main__":
    skel_main()
