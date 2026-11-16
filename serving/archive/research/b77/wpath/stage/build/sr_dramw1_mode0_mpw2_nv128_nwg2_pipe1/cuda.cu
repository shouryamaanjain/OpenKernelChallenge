#include <torch/types.h>
#include <cuda.h>
#include <cuda_runtime.h>
#include <torch/extension.h>
#define NV SR_NV
#define MPW SR_MPW
#define NWG SR_NWG
#define NXW SR_NXW
#define GS SR_GS
#define WQ SR_WQ
#define MODE SR_MODE
#define PIPE SR_PIPE
#define DRAMW SR_DRAMW
#define DRAIN SR_DRAIN
#define PP SR_PP
#define PPD SR_PPD
#define NSLOT SR_NSLOT
#define SMR SR_SMR
#define REGC SR_REGC
#define WUR SR_WUR
#define NUD SR_NUD

#include <cuda_bf16.h>
#include <stdint.h>
constexpr int NCONS = NWG * 128, NTHR = NCONS + NXW * 32;
constexpr int GRAN = 1152;
constexpr int MT = NWG * 4 * MPW;          // m-tiles per stage
constexpr int WB = MT * GRAN;              // weight bytes per stage
constexpr int XB = NV * 256;               // token tile bytes per stage (NV tokens x 128 K bf16)
constexpr int SLOTB = (WB + XB + 127) / 128 * 128;
constexpr int XPASS = 8;                   // token-tile pool: 8 passes x 32 stages (L2-resident)
#if SMR
constexpr int REG_SUPPORT = 56;
constexpr int REG_CONS = REGC ? REGC : (NWG == 2 ? 224 : NWG == 3 ? 152 : 104);
#endif
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_arrive_lane0(uint32_t bar, int lane) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.s32 p, %1, 0;\n@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar), "r"(lane) : "memory");
}
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory");
}
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAIT_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra WAIT_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory");
}
__device__ __forceinline__ void mbar_wait_s(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nWAITS_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1, %2;\n@!p bra WAITS_%=;\n}\n" ::"r"(bar), "r"(parity), "n"(1000000) : "memory");
}
__device__ __forceinline__ uint64_t l2_evict_first() { uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol)); return pol; }
__device__ __forceinline__ void tma_load_ef(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32);
}
// serving kernel cuh:567-600, verbatim
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}
// keeps a decoded word alive for ptxas at one issued instruction: a 16-B shared store under a runtime-false predicate
__device__ __forceinline__ void sink4(uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t never, uint32_t addr) {
  asm volatile("{\n.reg .pred p;\nsetp.ne.u32 p, %4, 0;\n@p st.shared.v4.u32 [%5], {%0, %1, %2, %3};\n}\n"
               ::"r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(never), "r"(addr));
}
__device__ __forceinline__ void nbar_sync(int id, int n) { asm volatile("bar.sync %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void nbar_arrive(int id, int n) { asm volatile("bar.arrive %0, %1;" ::"r"(id), "r"(n) : "memory"); }
__device__ __forceinline__ void wgmma_n128(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n128k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31,%32,%33,%34,%35,%36,%37,%38,%39,%40,%41,%42,%43,%44,%45,%46,%47,%48,%49,%50,%51,%52,%53,%54,%55,%56,%57,%58,%59,%60,%61,%62,%63}, {%64,%65,%66,%67}, %68, 1, 1, 1, 0;\n"
  : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31]), "+f"(d[32]), "+f"(d[33]), "+f"(d[34]), "+f"(d[35]), "+f"(d[36]), "+f"(d[37]), "+f"(d[38]), "+f"(d[39]), "+f"(d[40]), "+f"(d[41]), "+f"(d[42]), "+f"(d[43]), "+f"(d[44]), "+f"(d[45]), "+f"(d[46]), "+f"(d[47]), "+f"(d[48]), "+f"(d[49]), "+f"(d[50]), "+f"(d[51]), "+f"(d[52]), "+f"(d[53]), "+f"(d[54]), "+f"(d[55]), "+f"(d[56]), "+f"(d[57]), "+f"(d[58]), "+f"(d[59]), "+f"(d[60]), "+f"(d[61]), "+f"(d[62]), "+f"(d[63])
  : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc));
}


extern "C" __global__ void __launch_bounds__(NTHR, 1) rep(int nst, long long* out, float* sink, const unsigned char* gw, const unsigned char* gx) {
  extern __shared__ __align__(1024) unsigned char sm[];
  __shared__ __align__(8) uint64_t bars[3 * NSLOT];  // full, empty, descriptor (producer -> loader)
  __shared__ int zero_word;  // NUD: a 0 every thread loads, so the stage index is not provably warp-uniform
  const int tid = threadIdx.x;
  for (int i = tid; i < NSLOT * SLOTB / 4; i += NTHR)
    reinterpret_cast<uint32_t*>(sm)[i] = (uint32_t)(i * 2654435761u) & 0x3F3F3F3Fu;  // finite bf16 / sane codes
  const uint32_t b0 = smem_u32(bars), ring_s = smem_u32(sm);
  if (tid == 0) {
    zero_word = 0;
    for (int k = 0; k < NSLOT; ++k) {
      mbar_init(b0 + 8 * k, 2);                       // producer (weights) + loader (token tile)
      mbar_init(b0 + 8 * (NSLOT + k), NCONS / 32);    // one arrival per consumer warp
      mbar_init(b0 + 8 * (2 * NSLOT + k), 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int lane = tid & 31, warp = tid >> 5;
  if (tid >= NCONS) {
#if SMR
    asm volatile("setmaxnreg.dec.sync.aligned.u32 %0;\n" ::"n"(REG_SUPPORT));
#endif
    const int pw = warp - NCONS / 32;
    if (!PIPE || pw > 1 || lane != 0) return;
    if (pw == 0) {  // producer: weights of stage n into slot n % NSLOT
      const uint64_t pol = l2_evict_first();
      for (int n = 0; n < nst; ++n) {
        const int slot = n % NSLOT;
        mbar_wait_s(b0 + 8 * (NSLOT + slot), ((n / NSLOT) & 1) ^ 1);
        mbar_arrive(b0 + 8 * (2 * NSLOT + slot));
        mbar_expect_tx(b0 + 8 * slot, WB);
        if (DRAMW) tma_load_ef(ring_s + slot * SLOTB, gw + ((size_t)blockIdx.x * nst + n) * WB, WB, b0 + 8 * slot, pol);
        else tma_load_ef(ring_s + slot * SLOTB, gw + (size_t)((blockIdx.x * 7 + n) % 64) * WB, WB, b0 + 8 * slot, pol);
      }
    } else {  // loader: token tile of stage n after the producer's descriptor
      for (int n = 0; n < nst; ++n) {
        const int slot = n % NSLOT;
        mbar_wait_s(b0 + 8 * (2 * NSLOT + slot), (n / NSLOT) & 1);
        mbar_expect_tx(b0 + 8 * slot, XB);
        tma_load(ring_s + slot * SLOTB + WB, gx + ((size_t)(blockIdx.x % XPASS) * 32 + (n % 32)) * XB, XB, b0 + 8 * slot);
      }
    }
    return;
  }
#if SMR
  asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\n" ::"n"(REG_CONS));
#endif
  const int wg = warp >> 2, wi = warp & 3;
  int mt[MPW];
#pragma unroll
  for (int i = 0; i < MPW; i++) mt[i] = MPW == 2 ? 8 * wg + 4 * i + wi : 4 * wg + wi;
  float acc[MPW][NV / 2];
#pragma unroll
  for (int i = 0; i < MPW; i++)
#pragma unroll
    for (int j = 0; j < NV / 2; j++) acc[i][j] = 0.f;
  const uint32_t never = (uint32_t)(nst >> 30);  // 0 at run time, opaque to the compiler
  const int n0 = NUD ? *reinterpret_cast<volatile int*>(&zero_word) : 0;
  asm volatile("bar.sync 1, %0;" ::"n"(NCONS));
  long long t0 = clock64();
  unsigned long long g0;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  if (PP == 2 && wg > 0) { const long long tw = clock64() + (long long)PPD * wg; while (clock64() < tw) {} }
  constexpr int kWUR = WUR;
#pragma unroll kWUR
  for (int st = 0; st < nst; st++) {
    // NUD 1: the slot derives from a per-thread shared-memory load, as run_w's n0 (descriptor in vector registers)
    const int slot = (NSLOT & (NSLOT - 1)) ? (int)((unsigned)(st + n0) % NSLOT) : (int)((unsigned)(st + n0) & (NSLOT - 1));
    if (PIPE) mbar_wait(b0 + 8 * slot, (st / NSLOT) & 1);
    const uint64_t d0 = bdesc(ring_s + slot * SLOTB + WB);
    uint32_t sc[MPW];
    uint4 q[MPW][2];
    if (MODE != 2) {
#pragma unroll
      for (int i = 0; i < MPW; i++) {
        const unsigned char* g = sm + slot * SLOTB + mt[i] * GRAN;
        sc[i] = *reinterpret_cast<const uint32_t*>(g + 1024 + lane * 4);
#pragma unroll
        for (int jj = 0; jj < 2; jj++) q[i][jj] = *reinterpret_cast<const uint4*>(g + jj * 512 + lane * 16);
      }
    }
#pragma unroll
    for (int jj = 0; jj < 2; jj++) {
      uint32_t Sg[MPW], Sh[MPW];
      if (MODE != 2) {
#pragma unroll
        for (int i = 0; i < MPW; i++) { Sg[i] = scale2(sc[i], 2 * jj); Sh[i] = scale2(sc[i], 2 * jj + 1); }
      }
#pragma unroll
      for (int s0 = 0; s0 < 4; s0 += GS) {
        uint32_t A[GS][4 * MPW];
#pragma unroll
        for (int u = 0; u < GS; u++)
#pragma unroll
          for (int i = 0; i < MPW; i++) {
            if (MODE == 2) {
              A[u][4 * i] = 0x3F803F80u + (uint32_t)u; A[u][4 * i + 1] = 0x3F803F80u + (uint32_t)i;
              A[u][4 * i + 2] = 0x3F803F80u + (uint32_t)jj; A[u][4 * i + 3] = 0x3F803F80u + (uint32_t)s0;
            } else {
              dequant(sel4(q[i][jj], s0 + u), Sg[i], Sh[i], A[u][4 * i], A[u][4 * i + 1], A[u][4 * i + 2], A[u][4 * i + 3]);
            }
            if (MODE == 1 || MODE == 3) sink4(A[u][4 * i], A[u][4 * i + 1], A[u][4 * i + 2], A[u][4 * i + 3], never, ring_s + lane * 16);
          }
        if (MODE != 1) {
          if (PP == 1 && !(wg == 0 && st == 0 && jj == 0 && s0 == 0)) nbar_sync(2 + wg, 256);
          wg_fence();
#pragma unroll
          for (int u = 0; u < GS; u++) {
            uint64_t desc = (d0 & 0xFFFFFFFF00000000ull) |
                            (uint32_t)((uint32_t)d0 + (uint32_t)(((4 * jj + s0 + u) * (NV / 8) * 256) >> 4));
            if (NUD == 2) {  // descriptor in vector registers per k-step (R2UR before each HGMMA), as run_w's SASS
              uint32_t lo = (uint32_t)desc, hi = (uint32_t)(desc >> 32);
              asm volatile("mov.b32 %0, %0;" : "+r"(lo));
              asm volatile("mov.b32 %0, %0;" : "+r"(hi));
              desc = ((uint64_t)hi << 32) | lo;
            }
#pragma unroll
            for (int i = 0; i < MPW; i++) {
              if (MODE == 3) wgmma_n128(acc[i], 0x3F803F80u + (uint32_t)u, 0x3F803F80u + (uint32_t)i, 0x3F803F80u + (uint32_t)jj, 0x3F803F80u + (uint32_t)s0, desc);
              else wgmma_n128(acc[i], A[u][4 * i], A[u][4 * i + 1], A[u][4 * i + 2], A[u][4 * i + 3], desc);
            }
          }
          wg_commit();
          if (PP == 1) nbar_arrive(2 + (wg + 1) % NWG, 256);
          wg_wait<WQ>();
          // no drain: the previous stage's last group has retired once this stage's first wait returns
          if (PIPE && !DRAIN && jj == 0 && s0 == 0 && st > 0)
            mbar_arrive_lane0(b0 + 8 * (NSLOT + ((NSLOT & (NSLOT - 1)) ? (int)((unsigned)(st - 1) % NSLOT) : (int)((unsigned)(st - 1) & (NSLOT - 1)))), lane);
        }
      }
    }
    if (MODE != 1 && DRAIN) wg_wait<0>();
    if (PIPE && (DRAIN || MODE == 1)) mbar_arrive_lane0(b0 + 8 * (NSLOT + slot), lane);
  }
  if (MODE != 1) wg_wait<0>();
  if (PP == 1 && wg == 0) nbar_sync(2, 256);  // the last warpgroup's final arrival
  asm volatile("bar.sync 1, %0;" ::"n"(NCONS));
  long long t1 = clock64();
  unsigned long long g1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  float s = 0.f;
#pragma unroll
  for (int i = 0; i < MPW; i++)
#pragma unroll
    for (int j = 0; j < NV / 2; j++) s += acc[i][j];
  if (s == 1234.5f) sink[tid] = s;
  if (tid == 0) { out[2 * blockIdx.x] = t1 - t0; out[2 * blockIdx.x + 1] = (long long)(g1 - g0); }
}

int smem_bytes() { return NSLOT * SLOTB; }
std::vector<int64_t> attrs() {
  cudaFuncAttributes a; cudaFuncGetAttributes(&a, rep);
  return {a.numRegs, (int64_t)a.localSizeBytes, (int64_t)a.maxThreadsPerBlock, NSLOT * SLOTB};
}
void run(int nst, torch::Tensor out, torch::Tensor sink, int grid, torch::Tensor gw, torch::Tensor gx) {
  const int smem = NSLOT * SLOTB;
  cudaFuncSetAttribute(rep, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  rep<<<grid, NTHR, smem>>>(nst, reinterpret_cast<long long*>(out.data_ptr<int64_t>()), sink.data_ptr<float>(),
                            (const unsigned char*)gw.data_ptr(), (const unsigned char*)gx.data_ptr());
  TORCH_CHECK(cudaGetLastError() == cudaSuccess, "launch failed");
}
