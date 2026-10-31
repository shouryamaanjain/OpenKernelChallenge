OCC_CPP = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <vector>
__global__ void occ_dummy(int* out) {
  extern __shared__ int sm[];
  unsigned smid, nsm;
  asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  asm volatile("mov.u32 %0, %%nsmid;" : "=r"(nsm));
  unsigned long long t;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t));
  if (threadIdx.x == 0) {
    sm[0] = smid;
    const int b = blockIdx.x;
    out[3 * b] = (int)smid;
    out[3 * b + 1] = (int)(t & 0x7fffffff);
    unsigned cr; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(cr));
    unsigned cid; asm volatile("mov.u32 %0, %%clusterid.x;" : "=r"(cid));
    out[3 * b + 2] = (int)cid;
  }
  // stay resident a while so that clusters that do not fit start in a second wave
  unsigned long long t0 = t;
  while (true) { asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); if (t - t0 > 20000ull) break; }
}
std::vector<int64_t> occ_query(int64_t threads, int64_t smem) {
  cudaFuncSetAttribute(occ_dummy, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(occ_dummy, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  std::vector<int64_t> r;
  for (int c = 1; c <= 16; c++) {
    cudaLaunchConfig_t cfg = {};
    cfg.gridDim = dim3(c * 64, 1, 1);
    cfg.blockDim = dim3((unsigned)threads, 1, 1);
    cfg.dynamicSmemBytes = (size_t)smem;
    cudaLaunchAttribute at[1];
    at[0].id = cudaLaunchAttributeClusterDimension;
    at[0].val.clusterDim.x = c; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    cfg.attrs = at; cfg.numAttrs = 1;
    int n = -1;
    cudaError_t e = cudaOccupancyMaxActiveClusters(&n, (void*)occ_dummy, &cfg);
    r.push_back(e == cudaSuccess ? n : -100 - (int)e);
  }
  return r;
}
void occ_launch(torch::Tensor out, int64_t nblocks, int64_t c, int64_t threads, int64_t smem) {
  cudaFuncSetAttribute(occ_dummy, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);
  cudaFuncSetAttribute(occ_dummy, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)nblocks, 1, 1);
  cfg.blockDim = dim3((unsigned)threads, 1, 1);
  cfg.dynamicSmemBytes = (size_t)smem;
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = (unsigned)c; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = 1;
  cudaLaunchKernelEx(&cfg, occ_dummy, out.data_ptr<int>());
}
"""
OCC_DECL = "std::vector<int64_t> occ_query(int64_t threads, int64_t smem); void occ_launch(torch::Tensor out, int64_t nblocks, int64_t c, int64_t threads, int64_t smem);"


def occ_report(torch, load_inline, prn, name="okc_occ23"):
    m = load_inline(name, cpp_sources=OCC_DECL, cuda_sources=OCC_CPP, functions=["occ_query", "occ_launch"],
                    extra_cuda_cflags=["-O2", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    prn("OCC23", torch.cuda.get_device_name(), "SMs", torch.cuda.get_device_properties(0).multi_processor_count)
    for (thr, smem, tag) in [(128, 120 * 1024, "1/SM"), (128, 100 * 1024, "2/SM(100K)"), (512, 200 * 1024, "512thr 1/SM")]:
        r = m.occ_query(thr, smem)
        prn(f"OCC23 maxActiveClusters thr={thr} smem={smem // 1024}K ({tag}): " + " ".join(f"C{c + 1}:{v}" for c, v in enumerate(r)))
    # GPC map: clusters of 16 (and 8) at 1 CTA/SM; each cluster's SM ids
    for c in (16, 8, 4):
        nb = 132 // c * c
        out = torch.zeros(3 * nb, dtype=torch.int32, device="cuda")
        m.occ_launch(out, nb, c, 128, 120 * 1024)
        torch.cuda.synchronize()
        o = out.view(-1, 3).cpu().tolist()
        t0 = min(x[1] for x in o)
        groups = {}
        for b, (smid, t, cid) in enumerate(o):
            groups.setdefault(b // c, []).append((smid, (t - t0) / 1000.0))
        lines = []
        for g, v in sorted(groups.items()):
            sms = sorted(x[0] for x in v)
            lines.append(f"[{min(x[1] for x in v):.1f}us {sms[0]}-{sms[-1]}:" + ",".join(str(s) for s in sms) + "]")
        prn(f"OCC23 C{c} placement (start us, SM ids per cluster): " + " ".join(lines))

GTP_CPP = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <cstdint>
// per-SM random-row gather throughput: each CTA (128 threads, 1 per SM by smem) streams W random 128-byte K and V rows
// (cp.async 16 B, 8 lanes per row, 4-stage ring of 64-row tiles) and records its elapsed globaltimer and smid
template <int ST, int MODE>
__global__ void __launch_bounds__(128, 1) gtp_kernel(const uint8_t* __restrict__ kp, const uint8_t* __restrict__ vp,
                                                     const int* __restrict__ idx, int W, long long* out) {
  extern __shared__ __align__(128) uint8_t smem[];
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  const int* my = idx + (size_t)(MODE >= 2 ? (blockIdx.x >> 1) : blockIdx.x) * W;
  const int hoff = MODE == 2 ? (blockIdx.x & 1) * 64 : 0;
  unsigned long long t0, t1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  const int fc = lane & 7, tk = 4 * warp + (lane >> 3);
  const int nt = W / 64;
  int* sidx = reinterpret_cast<int*>(smem + ST * 64 * 256);
  for (int k = tid; k < W; k += 128) sidx[k] = __ldg(my + k);
  __syncthreads();
  auto issue = [&](int it) {
    if (it >= nt) return;
    uint8_t* st = smem + (it % ST) * 64 * 256;
    if (MODE == 3) {   // full-row requests by both CTAs of a pair (each would use one head's half)
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        const int r = tk + 16 * k;
        const int e = sidx[it * 64 + r];
        const uint32_t dk = (uint32_t)__cvta_generic_to_shared(st + r * 256 + fc * 16);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dk), "l"(kp + (size_t)e * 128 + fc * 16) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dk + 128), "l"(vp + (size_t)e * 128 + fc * 16) : "memory");
      }
    } else if (MODE == 2) {   // half rows: thread covers chunk (lane & 3) of rows 8 warp + (lane >> 2) + 32 k, k = 0, 1
      #pragma unroll
      for (int k = 0; k < 2; k++) {
        const int r = 8 * warp + (lane >> 2) + 32 * k, c = lane & 3;
        const int e = sidx[it * 64 + r];
        const uint32_t dk = (uint32_t)__cvta_generic_to_shared(st + r * 256 + c * 16);
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dk), "l"(kp + (size_t)e * 128 + hoff + c * 16) : "memory");
        asm volatile("cp.async.cg.shared.global.L2::128B [%0], [%1], 16;\n" :: "r"(dk + 128), "l"(vp + (size_t)e * 128 + hoff + c * 16) : "memory");
      }
    } else {
      #pragma unroll
      for (int k = 0; k < 4; k++) {
        const int r = tk + 16 * k;
        const int e = MODE == 1 ? (int)((blockIdx.x * W + it * 64 + r) & ((1 << 20) - 1)) : sidx[it * 64 + r];
        const uint32_t dk = (uint32_t)__cvta_generic_to_shared(st + r * 256 + fc * 16);
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dk), "l"(kp + (size_t)e * 128 + fc * 16) : "memory");
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" :: "r"(dk + 128), "l"(vp + (size_t)e * 128 + fc * 16) : "memory");
      }
    }
    asm volatile("cp.async.commit_group;\n" ::: "memory");
  };
  for (int k = 0; k < ST - 1; k++) issue(k);
  uint32_t acc = 0;
  for (int it = 0; it < nt; it++) {
    asm volatile("cp.async.wait_group %0;\n" :: "n"(ST - 2) : "memory");
    __syncthreads();
    acc += *reinterpret_cast<const uint32_t*>(smem + (it % ST) * 64 * 256 + tid * 4);
    __syncthreads();
    issue(it + ST - 1);
    if (it + ST - 1 >= nt) asm volatile("cp.async.commit_group;\n" ::: "memory");
  }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  if (tid == 0) {
    unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
    out[3 * blockIdx.x] = smid; out[3 * blockIdx.x + 1] = (long long)(t1 - t0); out[3 * blockIdx.x + 2] = (long long)t0;
  }
  if (acc == 0x12345678u) out[0] = -1;
}
template <int ST, int MODE> void gtp_go(torch::Tensor kp, torch::Tensor vp, torch::Tensor idx, int64_t W, int64_t nblk, torch::Tensor out, int per_sm) {
  const int smem = per_sm == 1 ? 210 * 1024 : (ST * 64 * 256 + (int)W * 4 + 1024);
  cudaFuncSetAttribute(gtp_kernel<ST, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  gtp_kernel<ST, MODE><<<(unsigned)nblk, 128, smem>>>(kp.data_ptr<uint8_t>(), vp.data_ptr<uint8_t>(), idx.data_ptr<int>(), (int)W,
                                            reinterpret_cast<long long*>(out.data_ptr<int64_t>()));
}
void gtp_launch(torch::Tensor kp, torch::Tensor vp, torch::Tensor idx, int64_t W, int64_t nblk, torch::Tensor out, int64_t st, int64_t per_sm, int64_t mode) {
  if (mode == 0) { if (st == 3) gtp_go<3, 0>(kp, vp, idx, W, nblk, out, per_sm); else if (st == 4) gtp_go<4, 0>(kp, vp, idx, W, nblk, out, per_sm); else gtp_go<8, 0>(kp, vp, idx, W, nblk, out, per_sm); }
  else if (mode == 1) { if (st == 3) gtp_go<3, 1>(kp, vp, idx, W, nblk, out, per_sm); else gtp_go<4, 1>(kp, vp, idx, W, nblk, out, per_sm); }
  else if (mode == 2) { if (st == 3) gtp_go<3, 2>(kp, vp, idx, W, nblk, out, per_sm); else if (st == 4) gtp_go<4, 2>(kp, vp, idx, W, nblk, out, per_sm); else gtp_go<8, 2>(kp, vp, idx, W, nblk, out, per_sm); }
  else { if (st == 3) gtp_go<3, 3>(kp, vp, idx, W, nblk, out, per_sm); else if (st == 4) gtp_go<4, 3>(kp, vp, idx, W, nblk, out, per_sm); else gtp_go<8, 3>(kp, vp, idx, W, nblk, out, per_sm); }
}
"""
GTP_DECL = "void gtp_launch(torch::Tensor kp, torch::Tensor vp, torch::Tensor idx, int64_t W, int64_t nblk, torch::Tensor out, int64_t st, int64_t per_sm, int64_t mode);"


CONFIGS3 = [(4, 1, 2, False), (8, 1, 2, False), (4, 2, 2, False), (4, 1, 3, False), (8, 1, 3, False), (4, 2, 3, False), (4, 1, 0, False), (3, 2, 0, False)]
CONFIGS = [(4, 1, 0, False), (8, 1, 0, False), (3, 2, 0, False), (4, 2, 0, False), (4, 1, 0, True), (3, 2, 0, True),
           (4, 1, 1, False), (3, 2, 1, False), (4, 1, 2, False), (8, 1, 2, False), (3, 2, 2, False), (4, 2, 2, False),
           (4, 1, 3, False), (8, 1, 3, False), (4, 2, 3, False)]


def gtp_report(torch, load_inline, prn, name="okc_gtp23"):
    import statistics
    m = load_inline(name, cpp_sources=GTP_DECL, cuda_sources=GTP_CPP, functions=["gtp_launch"],
                    extra_cuda_cflags=["-O2", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    nsm = torch.cuda.get_device_properties(0).multi_processor_count
    slots = 16 * 86001   # decode16 full pool
    kp = torch.randint(0, 255, (slots * 128,), dtype=torch.uint8, device="cuda")
    vp = torch.randint(0, 255, (slots * 128,), dtype=torch.uint8, device="cuda")
    flush = torch.ones(96 << 20, dtype=torch.float32, device="cuda")
    W = 64 * 64
    for (st, per_sm, mode, srt) in CONFIGS:
        nblk = nsm * per_sm
        nidx = nblk if mode < 2 else (nblk + 1) // 2
        idx = torch.randperm(slots, device="cuda")[:nidx * W].to(torch.int32)   # distinct rows (like a page table)
        if srt:
            idx = idx.view(nidx, W).sort(dim=1).values.contiguous().view(-1)
        out = torch.zeros(3 * nblk, dtype=torch.int64, device="cuda")
        per, tot = {}, []
        for rep in range(5):
            flush.sum(); torch.cuda.synchronize()
            m.gtp_launch(kp, vp, idx, W, nblk, out, st, per_sm, mode); torch.cuda.synchronize()
            o = out.view(-1, 3).cpu().tolist()
            t0 = min(x[2] for x in o)
            tot.append(max(x[2] + x[1] for x in o) - t0)
            for smid, el, s0 in o:
                per.setdefault(smid, []).append(el / 1000.0)
        med = {k: statistics.median(v) for k, v in per.items()}
        vals = sorted(med.values())
        span = statistics.median(tot)
        byts = nblk * W * 256 if mode < 2 else nidx * W * 256   # DRAM bytes (half-row CTA pairs share lines)
        prn(f"GTP23 mode {['random', 'sequential', 'random-half', 'pair-fullreq'][mode]}{' sorted' if srt else ''} ring {st} x {per_sm}/SM: span {span / 1000:.2f} us "
            f"({byts / (span * 1e-9) / 1e12:.2f} TB/s of K/V lines), per-SM us p10/p50/max {vals[len(vals) // 10]:.2f} "
            f"{vals[len(vals) // 2]:.2f} {vals[-1]:.2f}")
