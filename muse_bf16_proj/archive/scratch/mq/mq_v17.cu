// mq (v12: + MINI (ABL 512): 18-row CTAs = 16-row strip + 2-row mini (virtual rows 0 / 8, lanes 0-3), qkv N = 2304 on 128 CTAs; v11: Q > P allowed (slot of Q k-blocks, each warp takes Q / P consecutive ones, every warp uses every slot); v10: S = 1 epilogue = swizzled [token][row] FP32 partial tiles + LDS.128 phase sums + direct 8 B stores; v9 = v8 + phase-group sub-rings: slot s -> group s % (P/Q), physical slot group * NSG + (s / (P/Q)) % NSG;
// v14: S > 1 epilogue without the staging pass (tiles -> phase-sum chunks -> owner). v13: cluster arrive relaxed at start, wait only before the DSMEM sends, no exit sync.
// every consumer waits on every slot of its sub-ring in order, so a parity wait never aliases an older pending fill): m <= 32 GEMM on 12-bit d9 units with mma.sync m16n8k16 per warp (A = decoded W, B = x).
// CTA = R = NRG * 32 weight rows over one of S K ranges (S > 1: a cluster of S CTAs, rank r takes k-blocks
// [kb_begin(r), kb_end(r)), whole Q-slots). 1 producer warp (TMA: W bulk copy + x tiles per slot), C = NRG * P
// consumer warps (warp (g, ph): row group g, k-blocks kb_begin + ph, + P, ...), ESC: 1 side warp that gathers
// x[token][k] of this CTA's escaped weights and accumulates delta * x into an FP32 correction tile.
// A ring slot holds Q consecutive k-blocks: W [Q][NRG][2 strips][1536] + x [Q][8 MT tokens][128 B] (128B swizzle);
// the NRG * Q warps that use a slot release it right after copying their k-block into registers.
// Epilogue: K-phase partials summed through smem (+ corrections); S = 1: BF16 tile, coalesced 16 B stores;
// S > 1: rank r owns 16-row strips [r NSTR / S, (r + 1) NSTR / S): FP32 partials of non-owned rows go to their owner
// by st.async (mbarrier complete_tx), the owner sums the S contributions and stores its rows. One BF16 rounding.
// ABL: 2048 XW (x copies by a second producer warp), 256 ESC (exact), 1024 X3 (one 3D x copy per slot instead of Q 2D copies: the single producer thread issues
// one TMA copy per ~80-145 clk, too slow for 1 + Q copies per slot at the H200 stream rate); diagnostics 1 no mma,
// 2 no x loads, 8 no W loads, 16 no stores, 64 timeline (dbg).
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <cuda_bf16.h>
#include <cuda.h>
#include <cudaTypedefs.h>
#include <stdint.h>

namespace mq {
#define DEV __device__ __forceinline__
DEV uint32_t s2u(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
DEV void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(count)); }
DEV void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.relaxed.cta.shared::cta.b64 _, [%0], %1;" :: "r"(bar), "r"(bytes) : "memory");
}
DEV void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(bar) : "memory"); }
DEV void mbar_wait(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void mbar_wait_cl(uint32_t bar, uint32_t phase) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(phase) : "memory");
}
DEV void bulk_g2s(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t pol) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(pol) : "memory");
}
DEV void tma_2d(uint32_t dst, const CUtensorMap* map, int c0, int c1, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.2d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3}], [%4];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(bar) : "memory");
}
DEV void tma_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {
  asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
               :: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t prmt(uint32_t a, uint32_t b, uint32_t s) { uint32_t r; asm("prmt.b32 %0, %1, %2, %3;" : "=r"(r) : "r"(a), "r"(b), "r"(s)); return r; }
DEV void mma16816(float* d, const uint32_t* a, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]) : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
}
DEV long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
DEV uint32_t cl_rank() { uint32_t r; asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(r)); return r; }
DEV void cl_arrive() { asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory"); }
DEV void cl_wait() { asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory"); }
DEV uint32_t mapa(uint32_t a, uint32_t rank) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(rank)); return r; }
DEV void st_async4(uint32_t dst, float4 v, uint32_t bar) {
  asm volatile("st.async.shared::cluster.mbarrier::complete_tx::bytes.v4.f32 [%0], {%1, %2, %3, %4}, [%5];"
               :: "r"(dst), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w), "r"(bar) : "memory");
}

struct Params {
  const uint8_t* w;        // ILV: [KB / Q][G][WSLOT], else [G][KB / Q][WSLOT]; WSLOT = [Q][NRG][2][1536]
  __nv_bfloat16* out;      // [m, N]
  long long* dbg;          // [G S][C + 1][4]
  const uint2* esc;        // ESC: per-warp records [G S][C][32] uint32 (mq_records8), 0xFFFFFFFF pads
  const int* nesc;         // unused
  const __nv_bfloat16* x;  // x [m, K]
  int m, N, K, KB, G, maxe;
  uint32_t base4;
};

template <int MT, int NRG, int P, int Q, int NS, int ILV, int ABL, int S>
struct Cfg {
  static constexpr bool ESC = ABL & 256;
  static constexpr bool MINI = ABL & 512;                      // CTA = 18 rows (NRG must be 1)
  static constexpr int R = MINI ? 18 : NRG * 32, NSTR = MINI ? 1 : R / 16;
  static constexpr int WKB = MINI ? 1728 : NRG * 2 * 1536;    // W bytes per k-block
  static constexpr bool XW = ABL & 2048;                         // separate x producer warp (warp C + 1)
  static constexpr int C = NRG * P, THREADS = (C + 1 + (XW ? 1 : 0)) * 32;
  static_assert(!XW || C + 2 <= 16, "XW: at most 16 warps (17+ warps cap registers at 96)");
  static constexpr int WDATA = Q * WKB;                         // W bytes copied per slot
  static constexpr int WSLOT = (WDATA + 1023) / 1024 * 1024;    // padded: the x tiles after it stay 1024 B aligned
  static_assert(!MINI || (NRG == 1 && S == 1), "MINI: NRG 1, S 1");
  static constexpr int XT = 8 * MT * 128;
  static constexpr int XSLOT = Q * XT;
  static constexpr int SLOT = WSLOT + XSLOT;
  static constexpr int OWNMAX = 16 * ((NSTR + S - 1) / S);
  static constexpr int OFF_CORR = NS * SLOT;                     // ESC: per-warp records [C][MAXR] uint32
  static constexpr int MAXR = 32;
  static constexpr int OFF_RCV = OFF_CORR + (ESC ? C * MAXR * 4 : 0);
  static constexpr int OFF_BAR = OFF_RCV + (S > 1 ? S * OWNMAX * 8 * MT * 4 : 0);   // [src][8 MT tokens][OWNMAX rows]
  static constexpr int SMEM = 1024 + OFF_BAR + (2 * NS + 2) * 8;
  static constexpr int E = 2 * MT * 4;
  static constexpr int RED = C * 32 * (E > 32 ? E : 32) * 4;
  static constexpr int FIN = RED;                               // FP32 [R rows][32 tokens] (S > 1)
  static constexpr int OST = FIN + (S > 1 ? R * 32 * 4 : 0);    // BF16 [32 tokens][R rows]
  static_assert(P % Q == 0 || Q % P == 0, "P % Q or Q % P");
  static constexpr int NG = P >= Q ? P / Q : 1, NSG = NS / NG;  // phase groups, slots per group sub-ring
  static constexpr int UPS = P >= Q ? NRG * Q : NRG * P;        // warps using one slot (empty arrivals)
  static constexpr int KPW = Q > P ? Q / P : 1;                 // k-blocks of one warp in one slot
  static_assert(NS % NG == 0 && NSG >= 1, "NS % (P / Q)");
  static_assert(S >= 1 && S <= NSTR, "S");
  static_assert(OST + 32 * R * 2 <= OFF_CORR, "epilogue buffers");
  static_assert(SMEM <= 232448, "shared memory");
};

template <int MT, int NRG, int P, int Q, int NS, int ILV, int ABL, int S>
__global__ void __launch_bounds__(Cfg<MT, NRG, P, Q, NS, ILV, ABL, S>::THREADS, 1)
kern(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap xmap3, const __grid_constant__ Params p) {
  using CF = Cfg<MT, NRG, P, Q, NS, ILV, ABL, S>;
  constexpr int R = CF::R;
  extern __shared__ uint8_t smraw[];
  const uint32_t sb = (s2u(smraw) + 1023) & ~1023u;
  uint8_t* smp = smraw + (sb - s2u(smraw));
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int rank = S > 1 ? (int)cl_rank() : 0;
  const int blk = blockIdx.x / S;
  const int NSQ = p.KB / Q;
  const int kb_begin = Q * ((rank * NSQ) / S), kb_end = Q * (((rank + 1) * NSQ) / S);
  const int nsl = (kb_end - kb_begin) / Q, sg0 = kb_begin / Q;
  const int own0 = 16 * ((rank * CF::NSTR) / S), own1 = 16 * (((rank + 1) * CF::NSTR) / S);
  const uint32_t bar_full = sb + CF::OFF_BAR, bar_empty = bar_full + NS * 8, bar_rcv = bar_empty + NS * 8;
  const uint32_t bar_rec = bar_rcv + 8;
  const long long tstart = (p.dbg && (ABL & 64)) ? gtime() : 0;
  if (threadIdx.x == 0) {
    for (int i = 0; i < NS; i++) { mbar_init(bar_full + i * 8, 1); mbar_init(bar_empty + i * 8, CF::UPS); }
    mbar_init(bar_rcv, 1);
    mbar_init(bar_rec, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    if (S > 1) mbar_expect_tx(bar_rcv, (uint32_t)((S - 1) * (own1 - own0) * 8 * MT * 4));
  }
  __syncthreads();
  if (S > 1) cl_arrive();   // waited for only before the first remote write (epilogue)
  if (warp == CF::C) {   // producer
    if (lane == 0) {
      uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(pol));
      constexpr uint32_t BYTES = ((ABL & 8) ? 0 : CF::WDATA) + ((ABL & 2) ? 0 : CF::XSLOT);
      if (CF::ESC) {
        mbar_expect_tx(bar_rec, CF::C * CF::MAXR * 4);
        bulk_g2s(sb + CF::OFF_CORR, (const uint8_t*)p.esc + (size_t)blockIdx.x * CF::C * CF::MAXR * 4, CF::C * CF::MAXR * 4, bar_rec, pol);
      }
      for (int s = 0; s < nsl; s++) {
        const int u = s / CF::NG, slot = (s % CF::NG) * CF::NSG + u % CF::NSG, sg = sg0 + s;
        if (u >= CF::NSG) mbar_wait(bar_empty + slot * 8, ((u / CF::NSG) - 1) & 1);
        const uint32_t dst = sb + slot * CF::SLOT;
        if (BYTES) mbar_expect_tx(bar_full + slot * 8, BYTES); else mbar_arrive(bar_full + slot * 8);
        const uint8_t* src = ILV ? p.w + ((size_t)sg * p.G + blk) * CF::WDATA : p.w + ((size_t)blk * NSQ + sg) * CF::WDATA;
        if (!(ABL & 8)) bulk_g2s(dst, src, CF::WDATA, bar_full + slot * 8, pol);
        if (!(ABL & 2) && !CF::XW) {
#pragma unroll 1
          if constexpr (ABL & 1024) {   // X3: the slot's Q x tiles in ONE 3D copy ([64 k][8 MT tokens][Q k-blocks] view of x)
            tma_3d(dst + CF::WSLOT, &xmap3, 0, 0, sg * Q, bar_full + slot * 8);
          } else {
            for (int q = 0; q < Q; q++) tma_2d(dst + CF::WSLOT + q * CF::XT, &xmap, (sg * Q + q) * 64, 0, bar_full + slot * 8);
          }
        }
      }
      if (p.dbg && (ABL & 64)) p.dbg[((size_t)blockIdx.x * (CF::C + 1) + CF::C) * 4 + 0] = gtime() - tstart;
    }
    __syncwarp();
    return;   // no remote smem traffic targets the producer's state; each rank waits for its own incoming bytes
  }
  if (CF::XW && warp == CF::C + 1) {   // XW: x producer: same slot sequence and empty waits as the W producer; its copies
    if (lane == 0 && !(ABL & 2)) {     // complete_tx on the full barrier the W producer arms with W + x bytes (a transiently
      for (int s = 0; s < nsl; s++) {  // negative tx-count is legal; the phase also needs that producer's one arrival)
        const int u = s / CF::NG, slot = (s % CF::NG) * CF::NSG + u % CF::NSG, sg = sg0 + s;
        if (u >= CF::NSG) mbar_wait(bar_empty + slot * 8, ((u / CF::NSG) - 1) & 1);
        const uint32_t dst = sb + slot * CF::SLOT;
        if constexpr (ABL & 1024) {
          tma_3d(dst + CF::WSLOT, &xmap3, 0, 0, sg * Q, bar_full + slot * 8);
        } else {
#pragma unroll 1
          for (int q = 0; q < Q; q++) tma_2d(dst + CF::WSLOT + q * CF::XT, &xmap, (sg * Q + q) * 64, 0, bar_full + slot * 8);
        }
      }
    }
    __syncwarp();
    return;
  }
  // consumer warp (g, ph)
  const int g = warp / P, ph = warp % P;
  const int g8 = lane >> 2, t = lane & 3;
  float acc[2][MT][4];
#pragma unroll
  for (int r = 0; r < 2; r++)
#pragma unroll
    for (int i = 0; i < MT; i++) acc[r][i][0] = acc[r][i][1] = acc[r][i][2] = acc[r][i][3] = 0.f;
  const uint32_t woff0 = CF::MINI ? lane * 16 : (g * 2) * 1536 + lane * 16;
  uint32_t xoff[MT][2];
#pragma unroll
  for (int i = 0; i < MT; i++)
#pragma unroll
    for (int j = 0; j < 2; j++) xoff[i][j] = CF::WSLOT + (8 * i + g8) * 128 + (((2 * t + j) ^ g8) << 4);
  long long tfirst = 0;
  uint32_t recv = 0xFFFFFFFFu, rnext = 0xFFFFFFFFu;
  int eidx = 0, it = 0;
  bool recw = CF::ESC;
  for (int kb = kb_begin + ph; kb < kb_end; kb += P, it++) {
    const int s = (kb - kb_begin) / Q, u = s / CF::NG, slot = (s % CF::NG) * CF::NSG + u % CF::NSG;
    const int qpos = (kb - kb_begin) % Q;
    const bool first_in_slot = CF::KPW == 1 || qpos < P, last_in_slot = CF::KPW == 1 || qpos + P >= Q || kb + P >= kb_end;
    if (first_in_slot) mbar_wait(bar_full + slot * 8, (u / CF::NSG) & 1);
    const uint32_t woff = woff0 + qpos * CF::WKB;
    const uint32_t xq = qpos * CF::XT;
    if ((ABL & 64) && kb == kb_begin + ph) tfirst = gtime();
    const uint32_t base = sb + slot * CF::SLOT;
    uint4 wv[2][3], xv[MT][2];
    if (CF::MINI) {
#pragma unroll
      for (int q = 0; q < 3; q++) wv[0][q] = lds128(base + woff + q * 512);
      const uint32_t mo = base + (woff - lane * 16) + 1536 + (lane & 3) * 16;
#pragma unroll
      for (int q = 0; q < 3; q++) wv[1][q] = lane < 4 ? lds128(mo + q * 64) : make_uint4(0u, 0u, 0u, 0u);
    } else {
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
      for (int q = 0; q < 3; q++) wv[r][q] = lds128(base + woff + r * 1536 + q * 512);
    }
#pragma unroll
    for (int i = 0; i < MT; i++)
#pragma unroll
      for (int j = 0; j < 2; j++) xv[i][j] = lds128(base + xq + xoff[i][j]);
    if (last_in_slot) {
      __syncwarp();
      if (lane == 0) mbar_arrive(bar_empty + slot * 8);
    }
    uint32_t a[4][2][4];   // [st][strip][reg]
#pragma unroll
    for (int st = 0; st < 4; st++) {
#pragma unroll
      for (int r = 0; r < 2; r++) {
        const uint32_t lg = (&wv[r][0].x)[st], lg8 = (&wv[r][1].x)[st], cw = (&wv[r][2].x)[st];
        const uint32_t hg = (cw & 0x87878787u) + p.base4;
        const uint32_t hg8 = (__funnelshift_r(cw, cw, 4) & 0x87878787u) + p.base4;
        a[st][r][0] = prmt(lg, hg, 0x5140); a[st][r][1] = prmt(lg8, hg8, 0x5140);
        a[st][r][2] = prmt(lg, hg, 0x7362); a[st][r][3] = prmt(lg8, hg8, 0x7362);
      }
    }
    if (CF::ESC) {
      if (recw) {   // this warp's records landed with the ring head (one bulk copy)
        recw = false;
        mbar_wait(bar_rec, 0);
        recv = *(const volatile uint32_t*)(smp + CF::OFF_CORR + (warp * CF::MAXR + lane) * 4);
        rnext = __shfl_sync(0xffffffffu, recv, 0);
      }
      while ((rnext >> 24) == (uint32_t)it) {   // uniform; rare: patch this k-block's escaped high bytes
        // rec = it << 24 | idx << 16 (idx = (st * 2 + strip) * 4 + reg, 5 bits) | half << 13 | lane << 8 | high byte
        const uint32_t idx = (rnext >> 16) & 31u, L = (rnext >> 8) & 31u, sh = ((rnext >> 13) & 1u) ? 24u : 8u;
        const uint32_t msk = (uint32_t)(lane == (int)L) * (0xFFu << sh), v = (rnext & 0xFFu) << sh;
        switch (idx) {
#define MQ_PC(I) case I: a[(I) >> 3][((I) >> 2) & 1][(I) & 3] = (a[(I) >> 3][((I) >> 2) & 1][(I) & 3] & ~msk) | (v & msk); break;
          MQ_PC(0) MQ_PC(1) MQ_PC(2) MQ_PC(3) MQ_PC(4) MQ_PC(5) MQ_PC(6) MQ_PC(7)
          MQ_PC(8) MQ_PC(9) MQ_PC(10) MQ_PC(11) MQ_PC(12) MQ_PC(13) MQ_PC(14) MQ_PC(15)
          MQ_PC(16) MQ_PC(17) MQ_PC(18) MQ_PC(19) MQ_PC(20) MQ_PC(21) MQ_PC(22) MQ_PC(23)
          MQ_PC(24) MQ_PC(25) MQ_PC(26) MQ_PC(27) MQ_PC(28) MQ_PC(29) MQ_PC(30) MQ_PC(31)
#undef MQ_PC
        }
        eidx++;
        rnext = eidx < CF::MAXR ? __shfl_sync(0xffffffffu, recv, eidx & 31) : 0xFFFFFFFFu;
      }
    }
#pragma unroll
    for (int st = 0; st < 4; st++) {
#pragma unroll
      for (int r = 0; r < 2; r++) {
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const uint32_t b0 = (&xv[i][st >> 1].x)[2 * (st & 1)], b1 = (&xv[i][st >> 1].x)[2 * (st & 1) + 1];
          if (ABL & 1) acc[r][i][0] += __int_as_float((a[st][r][0] ^ a[st][r][3] ^ b0 ^ b1) & 0x3f00ffffu);
          else mma16816(acc[r][i], a[st][r], b0, b1);
        }
      }
    }
  }
  const long long tloop = (ABL & 64) ? gtime() : 0;
  asm volatile("bar.sync 1, %0;" :: "n"(CF::C * 32));
  float* red = (float*)smp;
  constexpr int E = CF::E;
  if (S == 1) {
    // partial tile of warp (g, ph): [32 tok][32 rows] FP32, physical row = row ^ (8 * ((tok >> 1) & 3)) (conflict-free STS)
    float* tile = red + (g * P + ph) * 1024;
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int row = CF::MINI && r == 1 ? 16 + ((q & 2) ? 1 : 0) : r * 16 + g8 + ((q & 2) ? 8 : 0);
          const int tok = 8 * i + 2 * t + (q & 1);
          if (!CF::MINI || r == 0 || g8 == 0) tile[tok * 32 + (row ^ (8 * ((tok >> 1) & 3)))] = acc[r][i][q];
        }
    asm volatile("bar.sync 2, %0;" :: "n"(CF::C * 32));
    if (CF::MINI) {   // 18 rows: 2-row chunks (4 B stores), 9 per token
      const int j = ph * 32 + lane;
      for (int c = j; c < 8 * MT * 9; c += 32 * P) {
        const int tok = c / 9, row0 = (c % 9) * 2;
        if (tok >= p.m) continue;
        const int sw = 8 * ((tok >> 1) & 3);
        float v0 = 0.f, v1 = 0.f;
#pragma unroll
        for (int q = 0; q < P; q++) {
          const float* tq = red + (g * P + q) * 1024 + tok * 32;
          v0 += tq[row0 ^ sw]; v1 += tq[(row0 + 1) ^ sw];
        }
        __nv_bfloat162 pr = __floats2bfloat162_rn(v0, v1);
        if (!(ABL & 16)) *(__nv_bfloat162*)(p.out + (size_t)tok * p.N + blk * R + row0) = pr;
      }
    } else {
    // thread (g, j) of the row group sums chunks c = j, j + 32 P, .. of 4 rows x 1 token (256 chunks / group)
    const int j = ph * 32 + lane;
    for (int c = j; c < 8 * MT * 8; c += 32 * P) {
      const int tok = c >> 3, row0 = (c & 7) * 4;
      if (tok >= p.m) continue;
      const int prow = row0 ^ (8 * ((tok >> 1) & 3));
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int q = 0; q < P; q++) {
        const float4 u = *(const float4*)(red + (g * P + q) * 1024 + tok * 32 + prow);
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
      }
      __nv_bfloat162 lo2 = __floats2bfloat162_rn(v.x, v.y), hi2 = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk; pk.x = *(uint32_t*)&lo2; pk.y = *(uint32_t*)&hi2;
      if (!(ABL & 16)) *(uint2*)(p.out + (size_t)tok * p.N + blk * R + g * 32 + row0) = pk;
    }
    }
  } else {
    // S > 1 (v14): swizzled [token][row] tiles as for S = 1, phase sums of 4-row x 1-token chunks with LDS.128, and each
    // chunk goes straight to the rank owning its rows (st.async into the owner's [src][token][row] receive slots; own
    // rows by a plain store). The owner sums the S float4 of a chunk and stores 4 BF16 (8 B). No staging pass.
    constexpr int NTOK = 8 * MT;
    float* tile = red + (g * P + ph) * 1024;
#pragma unroll
    for (int r = 0; r < 2; r++)
#pragma unroll
      for (int i = 0; i < MT; i++)
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const int row = r * 16 + g8 + ((q & 2) ? 8 : 0);
          const int tok = 8 * i + 2 * t + (q & 1);
          tile[tok * 32 + (row ^ (8 * ((tok >> 1) & 3)))] = acc[r][i][q];
        }
    asm volatile("bar.sync 2, %0;" :: "n"(CF::C * 32));
    cl_wait();   // every rank has initialised its receive barrier (arrived at kernel start)
    const uint32_t rcv = sb + CF::OFF_RCV;
    const int j = ph * 32 + lane;
    for (int c = j; c < NTOK * 8; c += 32 * P) {
      const int tok = c >> 3, row0 = (c & 7) * 4;
      const int prow = row0 ^ (8 * ((tok >> 1) & 3));
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int q = 0; q < P; q++) {
        const float4 u = *(const float4*)(red + (g * P + q) * 1024 + tok * 32 + prow);
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
      }
      const int rloc = g * 32 + row0;
      int ow = 0;
#pragma unroll
      for (int r2 = 1; r2 < S; r2++) ow += rloc >= 16 * ((r2 * CF::NSTR) / S);
      const int o0 = 16 * ((ow * CF::NSTR) / S);
      const uint32_t off = (uint32_t)(((rank * NTOK + tok) * CF::OWNMAX + (rloc - o0)) * 4);
      if (ow == rank) *(float4*)(smp + CF::OFF_RCV + off) = v;
      else st_async4(mapa(rcv + off, ow), v, mapa(bar_rcv, ow));
    }
    asm volatile("bar.sync 3, %0;" :: "n"(CF::C * 32));   // own-rank chunks stored by other threads of this CTA
    mbar_wait_cl(bar_rcv, 0);                               // the other ranks' chunks landed
    const int nq = (own1 - own0) >> 2;
    for (int idx = threadIdx.x; idx < NTOK * nq; idx += CF::C * 32) {
      const int tok = idx / nq, ch = idx - tok * nq;
      float4 v = make_float4(0.f, 0.f, 0.f, 0.f);
#pragma unroll
      for (int src = 0; src < S; src++) {
        const float4 u = *(const float4*)(smp + CF::OFF_RCV + ((src * NTOK + tok) * CF::OWNMAX + ch * 4) * 4);
        v.x += u.x; v.y += u.y; v.z += u.z; v.w += u.w;
      }
      __nv_bfloat162 lo2 = __floats2bfloat162_rn(v.x, v.y), hi2 = __floats2bfloat162_rn(v.z, v.w);
      uint2 pk; pk.x = *(uint32_t*)&lo2; pk.y = *(uint32_t*)&hi2;
      if (!(ABL & 16) && tok < p.m) *(uint2*)(p.out + (size_t)tok * p.N + blk * R + own0 + ch * 4) = pk;
    }
  }
  if (p.dbg && (ABL & 64) && lane == 0) {
    long long* d = p.dbg + ((size_t)blockIdx.x * (CF::C + 1) + warp) * 4;
    d[0] = tfirst - tstart; d[1] = tloop - tstart; d[2] = gtime() - tstart; d[3] = tstart;
  }
}
}  // namespace mq

static PFN_cuTensorMapEncodeTiled_v12000 mq_get_encode() {
  static PFN_cuTensorMapEncodeTiled_v12000 fn = nullptr;
  if (!fn) {
    cudaDriverEntryPointQueryResult q;
    cudaGetDriverEntryPoint("cuTensorMapEncodeTiled", (void**)&fn, cudaEnableDefault, &q);
    TORCH_CHECK(fn != nullptr, "cuTensorMapEncodeTiled not found");
  }
  return fn;
}

#ifndef MQ_LIST
#define MQ_LIST(X) X(4, 2, 4, 4, 5, 1, 256, 1)
#endif

void mq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t KB, int64_t base, int64_t MT, int64_t NRG,
            int64_t P, int64_t Q, int64_t NS, int64_t ILV, int64_t abl, int64_t S, torch::Tensor dbg, torch::Tensor esc,
            torch::Tensor nesc) {
  const int m = x.size(0), K = x.size(1), N = out.size(1);
  TORCH_CHECK(m >= 1 && m <= 8 * MT && K == KB * 64 && KB % Q == 0 && (P % Q == 0 || Q % P == 0) && (KB / Q) >= S, "mq: shape");
  TORCH_CHECK((abl & 512) ? (N % 18 == 0 && NRG == 1) : N % (NRG * 32) == 0, "mq: N");
  mq::Params p;
  p.w = (const uint8_t*)w.data_ptr(); p.out = (__nv_bfloat16*)out.data_ptr();
  p.dbg = dbg.numel() ? (long long*)dbg.data_ptr() : nullptr;
  p.esc = esc.numel() ? (const uint2*)esc.data_ptr() : nullptr;
  p.nesc = nesc.numel() ? (const int*)nesc.data_ptr() : nullptr;
  p.x = (const __nv_bfloat16*)x.data_ptr();
  p.m = m; p.N = N; p.K = K; p.KB = (int)KB; p.G = (abl & 512) ? N / 18 : N / (NRG * 32);
  p.maxe = nesc.numel() ? (int)(esc.numel() / 2 / nesc.numel()) : 0;
  TORCH_CHECK(!(abl & 256) || esc.numel() == (int64_t)p.G * S * NRG * P * 32, "mq: escape records");
  p.base4 = (uint32_t)base * 0x01010101u;
  CUtensorMap xmap;
  cuuint64_t dims[2] = {(cuuint64_t)K, (cuuint64_t)m};
  cuuint64_t strides[1] = {(cuuint64_t)K * 2};
  cuuint32_t box[2] = {64, (cuuint32_t)(8 * MT)};
  cuuint32_t estr[2] = {1, 1};
  CUresult r = mq_get_encode()(&xmap, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 2, x.data_ptr(), dims, strides, box, estr,
                               CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                               CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
  TORCH_CHECK(r == CUDA_SUCCESS, "mq: x tensor map failed ", (int)r);
  // X3 (abl 1024): x viewed as [KB][m][64] (dims {64, m, KB}, strides {K * 2, 128} B): one copy = Q tiles of 64 k x 8 MT
  // tokens in the same 128B-swizzled [q][token][64] layout as Q separate 2D copies (XT = 8 MT * 128 B, 1024 B aligned)
  CUtensorMap xmap3;
  {
    cuuint64_t d3[3] = {64, (cuuint64_t)m, (cuuint64_t)(K / 64)};
    cuuint64_t s3[2] = {(cuuint64_t)K * 2, 128};
    cuuint32_t b3[3] = {64, (cuuint32_t)(8 * MT), (cuuint32_t)Q};
    cuuint32_t e3[3] = {1, 1, 1};
    CUresult r3 = mq_get_encode()(&xmap3, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, x.data_ptr(), d3, s3, b3, e3,
                                  CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
                                  CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
    TORCH_CHECK(!(abl & 1024) || r3 == CUDA_SUCCESS, "mq: 3D x tensor map failed ", (int)r3);
  }
  auto st = at::cuda::getCurrentCUDAStream();
#define MQL(mt, nrg, pp, qq, ns, ilv, ab, ss)                                                           \
  if (MT == mt && NRG == nrg && P == pp && Q == qq && NS == ns && ILV == ilv && abl == ab && S == ss) {  \
    using CF = mq::Cfg<mt, nrg, pp, qq, ns, ilv, ab, ss>;                                               \
    auto kf = mq::kern<mt, nrg, pp, qq, ns, ilv, ab, ss>;                                               \
    static bool init = false;                                                                           \
    if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, CF::SMEM); init = true; } \
    cudaLaunchConfig_t cfg = {};                                                                        \
    cfg.gridDim = dim3(p.G * ss); cfg.blockDim = dim3(CF::THREADS); cfg.dynamicSmemBytes = CF::SMEM;    \
    cfg.stream = st;                                                                                    \
    cudaLaunchAttribute at[1];                                                                          \
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = ss;                        \
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                             \
    cfg.attrs = at; cfg.numAttrs = ss > 1 ? 1 : 0;                                                      \
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, xmap3, p);                                              \
    TORCH_CHECK(e == cudaSuccess, "mq launch failed: ", cudaGetErrorString(e));                         \
    return;                                                                                             \
  }
  MQ_LIST(MQL)
  TORCH_CHECK(false, "mq: no instantiation");
}
