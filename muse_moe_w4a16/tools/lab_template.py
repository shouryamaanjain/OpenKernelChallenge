import os
# ---------------- lab: H200 A/B timing of compile-time variants + base timeline (diagnostics only, inside prepare) ------
LAB_VARIANTS = @VARIANTS@
_LAB_KEY = []  # key lines reprinted at the end of the run
_LAB_MODS = {}
_DIAG_COUNTS = {
    "d1x2": (1, [1, 1]),
    "d1": (1, [1, 1, 1]),
    "d1x4": (1, [1, 1, 1, 1]),
    "d16": (16, [16, 4, 3, 2, 2, 1, 1, 1, 1, 1]),
    "d16n": (16, [4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1]),
    "d32": (32, [18, 9, 5, 4, 3, 3, 2, 2, 2, 1, 1, 1, 1, 1, 1]),
    "d32n": (32, [8, 7, 6, 4, 4, 3, 3, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1, 1]),
    "v1": (8, [3, 2, 2, 1, 1, 1, 1, 1, 1]),
    "v16": (128, [49, 38, 31, 25, 16, 12, 7, 5, 3, 3, 2, 2, 2, 2, 1, 1, 1, 1, 1]),
    "v32": (256, [36, 34, 32, 31, 27, 25, 19, 12, 11, 11, 10, 10, 9, 9, 8, 6, 6, 5, 4, 3, 2, 2, 2, 1, 1]),
    # the decode-layer session's routing (busiest GPU of its judge-like router seed)
    "Ld32": (32, [23, 7, 5, 4, 4, 3, 2, 1, 1, 1]),
    "Lv16": (128, [58, 34, 21, 15, 15, 13, 9, 4, 4, 3, 2, 2, 2, 1, 1, 1, 1]),
    "Lv32": (256, [106, 57, 35, 26, 24, 23, 20, 15, 10, 8, 7, 6, 6, 5, 5, 4, 4, 3, 3, 2, 1]),
    # W-only routings: all 32 local experts with the same token count (every unit a W unit of one token variant)
    "W16a": (64, [16] * 32),
    "W32a": (128, [32] * 32),
    "W48a": (192, [48] * 32),
}


def _diag_inputs(bs, counts, device):
    ids = torch.full((bs, 8), -1, dtype=torch.int64)
    fill = [0] * bs
    start = 0
    for e, c in enumerate(counts):
        for i in range(c):
            t = (start + i) % bs
            ids[t, fill[t]] = e
            fill[t] += 1
        start += c
    for t in range(bs):
        nxt = 32 + (t * 7) % 200
        while fill[t] < 8:
            ids[t, fill[t]] = nxt
            fill[t] += 1
            nxt += 1
    g = torch.Generator().manual_seed(1)
    x = torch.randn((bs, 4096), generator=g).to(torch.bfloat16)
    w = torch.rand((bs, 8), generator=g)
    w = w / w.sum(-1, keepdim=True)
    return {"hidden_states": x.to(device), "topk_ids": ids.to(torch.int32).to(device),
            "topk_weights": w.float().to(device),
            "config": {"local_start": 0, "local_count": 32}}


# judge-like routings: generate_input's 'normal' distribution (busiest-GPU rotation), seeds whose experts / 8-column
# passes / max / pairs sit at the median of 300 samples (computed offline with the reference's generator)
_JL_SEEDS = {"J8": (8, 20053), "J16": (16, 20127), "J32": (32, 20276), "J128": (128, 20221), "J256": (256, 20059)}
# shapes timed in the A/B table (the diag routings keep serving the analyzers)
_LAB_TIME_SHAPES = ["d1", "d16", "d32n", "v1", "v16", "v32", "J8", "J16", "J32", "J128", "J256", "W16a", "W32a", "W48a"]


def _jl_inputs(bs, seed, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((bs, 4096), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((bs, 256), generator=gen, device=device)
    z = torch.randn((256,), generator=gen, device=device)
    u = torch.rand((256,), generator=gen, device=device).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(8, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),
            "config": {"local_start": 0, "local_count": 32}}


def _all_shapes(names=None):
    for name in (names if names is not None else list(_DIAG_COUNTS) + list(_JL_SEEDS)):
        if name in _DIAG_COUNTS:
            bs, counts = _DIAG_COUNTS[name]
            yield name, bs, counts, _diag_inputs(bs, counts, "cuda")
        elif name in _JL_SEEDS:
            bs, seed = _JL_SEEDS[name]
            d = _jl_inputs(bs, seed)
            ids = d["topk_ids"].long().flatten()
            cnt = torch.bincount(ids[ids < 32], minlength=32)
            yield name, bs, sorted(cnt[cnt > 0].tolist(), reverse=True), d


def _lab_shapes():
    for name in _LAB_TIME_SHAPES:
        if name in _DIAG_COUNTS:
            bs, counts = _DIAG_COUNTS[name]
            yield name, bs, counts, _diag_inputs(bs, counts, "cuda")
        elif name in _JL_SEEDS:
            bs, seed = _JL_SEEDS[name]
            d = _jl_inputs(bs, seed)
            ids = d["topk_ids"].long().flatten()
            cnt = torch.bincount(ids[ids < 32], minlength=32)
            yield name, bs, sorted(cnt[cnt > 0].tolist(), reverse=True), d


WLOOP_SRC = r'''
#include <torch/extension.h>
#include <cuda_bf16.h>
#include <stdint.h>
constexpr int NSLOT = 4, GRAN = 1152, STAGE = 32 * GRAN, WMT = 16, WST = WMT * GRAN;
__device__ __forceinline__ uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive_lane0(uint32_t bar, int lane) {
  asm volatile("{\n.reg .pred p;\nsetp.eq.s32 p, %1, 0;\n@p mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];\n}\n" ::"r"(bar), "r"(lane) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) {
  asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ bool mbar_try1(uint32_t bar, uint32_t parity) {
  uint32_t ok; asm volatile("{\n.reg .pred p;\nmbarrier.try_wait.parity.shared::cta.b64 p, [%1], %2;\nselp.u32 %0, 1, 0, p;\n}\n" : "=r"(ok) : "r"(bar), "r"(parity) : "memory"); return ok; }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  const long long t0 = clock64();
  while (!mbar_try1(bar, parity)) if (clock64() - t0 > 4000000000ll) asm volatile("trap;"); }
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ uint32_t hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ void wg_fence() { asm volatile("wgmma.fence.sync.aligned;\n" ::: "memory"); }
__device__ __forceinline__ void wg_commit() { asm volatile("wgmma.commit_group.sync.aligned;\n" ::: "memory"); }
template <int K> __device__ __forceinline__ void wg_wait() { asm volatile("wgmma.wait_group.sync.aligned %0;\n" ::"n"(K) : "memory"); }
__device__ __forceinline__ void wgmma_n16(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n16k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9,%10,%11}, %12, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
__device__ __forceinline__ void wgmma_n32(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n32k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15}, {%16,%17,%18,%19}, %20, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
__device__ __forceinline__ void wgmma_n48(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n48k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23}, {%24,%25,%26,%27}, %28, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
__device__ __forceinline__ void wgmma_n64(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  asm volatile("wgmma.mma_async.sync.aligned.m64n64k16.f32.bf16.bf16 {%0,%1,%2,%3,%4,%5,%6,%7,%8,%9,%10,%11,%12,%13,%14,%15,%16,%17,%18,%19,%20,%21,%22,%23,%24,%25,%26,%27,%28,%29,%30,%31}, {%32,%33,%34,%35}, %36, 1, 1, 1, 0;\n"
               : "+f"(d[0]), "+f"(d[1]), "+f"(d[2]), "+f"(d[3]), "+f"(d[4]), "+f"(d[5]), "+f"(d[6]), "+f"(d[7]), "+f"(d[8]), "+f"(d[9]), "+f"(d[10]), "+f"(d[11]), "+f"(d[12]), "+f"(d[13]), "+f"(d[14]), "+f"(d[15]), "+f"(d[16]), "+f"(d[17]), "+f"(d[18]), "+f"(d[19]), "+f"(d[20]), "+f"(d[21]), "+f"(d[22]), "+f"(d[23]), "+f"(d[24]), "+f"(d[25]), "+f"(d[26]), "+f"(d[27]), "+f"(d[28]), "+f"(d[29]), "+f"(d[30]), "+f"(d[31])
               : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "l"(desc)); }
template <int N> __device__ __forceinline__ void wgmma(float* d, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint64_t desc) {
  if constexpr (N == 16) wgmma_n16(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 32) wgmma_n32(d, a0, a1, a2, a3, desc);
  else if constexpr (N == 48) wgmma_n48(d, a0, a1, a2, a3, desc);
  else wgmma_n64(d, a0, a1, a2, a3, desc); }
__device__ __forceinline__ uint64_t bdesc(uint32_t addr) {
  return (uint64_t)((addr >> 4) & 0x3FFF) | ((uint64_t)(128 >> 4) << 16) | ((uint64_t)(256 >> 4) << 32); }
__device__ __forceinline__ uint32_t scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void dequant(uint32_t q, uint32_t Sg, uint32_t Sh, uint32_t& a0, uint32_t& a1, uint32_t& a2, uint32_t& a3) {
  a0 = hmul2(q & 0x81C081C0u, Sg);
  a1 = hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
  a2 = hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
  a3 = hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
}

__device__ __forceinline__ void mma16816(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1)); }
__device__ __forceinline__ void ldsm4(uint32_t addr, uint32_t& r0, uint32_t& r1, uint32_t& r2, uint32_t& r3) {
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];" : "=r"(r0), "=r"(r1), "=r"(r2), "=r"(r3) : "r"(addr)); }
template <int NV, int MODE>
__global__ void __launch_bounds__(384, 1) wloop(const uint8_t* src, int units, long long* cyc, float* out) {
  extern __shared__ __align__(1024) unsigned char ring[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const uint32_t ring_s = smem_u32(ring), bars_s = ring_s + NSLOT * STAGE;
  constexpr int NST = 32;
  constexpr uint32_t BYTES = WST + NV * 256;
  const bool stat = MODE == 1 || MODE == 3 || MODE == 6;
  if (threadIdx.x == 0) {
    for (int s = 0; s < NSLOT; s++) {
      mbar_init(bars_s + s * 8, MODE == 7 ? 2 : 1); mbar_init(bars_s + (NSLOT + s) * 8, 8);
      mbar_init(bars_s + (2 * NSLOT + s) * 8, 1);
    }
    mbar_init(bars_s + 3 * NSLOT * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const int total = units * NST;
  if (warp >= 8) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 56;\n");
    if (MODE == 7) {
      if (warp == 8 && lane == 0) {
        for (int n = 0; n < total; n++) {
          const int slot = n % NSLOT;
          mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
          asm volatile("mbarrier.arrive.relaxed.cta.shared::cta.b64 _, [%0];" ::"r"(bars_s + (2 * NSLOT + slot) * 8) : "memory");
          mbar_expect_tx(bars_s + slot * 8, WST);
          tma_load(ring_s + slot * STAGE, src + (size_t)(n % 16) * STAGE, WST, bars_s + slot * 8);
        }
      } else if (warp == 10 && lane == 0) {
        for (int n = 0; n < total; n++) {
          const int slot = n % NSLOT;
          mbar_wait(bars_s + (2 * NSLOT + slot) * 8, (n / NSLOT) & 1);
          mbar_expect_tx(bars_s + slot * 8, NV * 256);
          tma_load(ring_s + slot * STAGE + WST, src + (size_t)(n % 16) * STAGE + WST, NV * 256, bars_s + slot * 8);
        }
      } else if (warp == 9) {
        // reducer-like: waits on a barrier phase that completes only at the end
        mbar_wait(bars_s + 3 * NSLOT * 8, 0);
      } else if (warp == 11) {
        volatile int* flag = reinterpret_cast<volatile int*>(cyc + 132 * 8 + blockIdx.x);  // never set
        while (!__all_sync(0xffffffffu, *flag != 0)) { __nanosleep(200); if (*reinterpret_cast<volatile int*>(ring + NSLOT * STAGE + 3 * NSLOT * 8 + 8)) break; }
      }
      return;
    }
    if (warp == 8 && lane == 0) {
      const int nload = stat ? NSLOT : total;
      for (int n = 0; n < nload; n++) {
        const int slot = n % NSLOT;
        if (MODE != 4) mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
        mbar_expect_tx(bars_s + slot * 8, BYTES);
        const uint8_t* s = src + (size_t)(n % 16) * STAGE;
        tma_load(ring_s + slot * STAGE, s, WST, bars_s + slot * 8);
        tma_load(ring_s + slot * STAGE + WST, s + WST, NV * 256, bars_s + slot * 8);
      }
    }
    return;
  }
  asm volatile("setmaxnreg.inc.sync.aligned.u32 224;\n");
  const int wg = warp >> 2, wi = warp & 3;
  const int m0 = 8 * wg + wi, m1 = m0 + 4;
  if (stat) {
    for (int s = 0; s < NSLOT; s++) mbar_wait(bars_s + s * 8, 0);
  }
  float tot = 0.f;
  const long long t0 = clock64();
  for (int u = 0; u < units; u++) {
    float acc0[NV / 2], acc1[NV / 2];
#pragma unroll
    for (int i = 0; i < NV / 2; i++) { acc0[i] = 0.f; acc1[i] = 0.f; }
    if constexpr (MODE >= 5) {
#pragma unroll 1
      for (int st = 0; st < NST; st++) {
        const int n = u * NST + st, slot = n % NSLOT;
        if (MODE == 5) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
        const unsigned char* ga = ring + slot * STAGE + m0 * GRAN;
        const unsigned char* gb = ring + slot * STAGE + m1 * GRAN;
        const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
        const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
        uint4 qa[2], qb[2];
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
          qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
        }
        const uint32_t bb = ring_s + slot * STAGE + WST + (lane >> 3) * 128 + (lane & 7) * 16;
#pragma unroll
        for (int jj = 0; jj < 2; jj++) {
          const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
          const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
          for (int s4 = 0; s4 < 4; s4++) {
            const int ks = 4 * jj + s4;
            uint32_t b[NV / 4];
#pragma unroll
            for (int h = 0; h < NV / 16; h++) ldsm4(bb + ks * (NV / 8) * 256 + h * 512, b[4 * h], b[4 * h + 1], b[4 * h + 2], b[4 * h + 3]);
            uint32_t a[8];
            dequant(sel4(qa[jj], s4), Sga, Sha, a[0], a[1], a[2], a[3]);
            dequant(sel4(qb[jj], s4), Sgb, Shb, a[4], a[5], a[6], a[7]);
#pragma unroll
            for (int t = 0; t < NV / 8; t++) {
              mma16816(acc0 + 4 * t, a[0], a[1], a[2], a[3], b[2 * t], b[2 * t + 1]);
              mma16816(acc1 + 4 * t, a[4], a[5], a[6], a[7], b[2 * t], b[2 * t + 1]);
            }
          }
        }
        if (MODE == 5) mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
      }
    } else
#pragma unroll 1
    for (int st = 0; st < NST; st++) {
      const int n = u * NST + st, slot = n % NSLOT;
      if (!stat) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
      const uint64_t d0 = bdesc(ring_s + slot * STAGE + WST);
      const unsigned char* ga = ring + slot * STAGE + m0 * GRAN;
      const unsigned char* gb = ring + slot * STAGE + m1 * GRAN;
      const uint32_t sa = *reinterpret_cast<const uint32_t*>(ga + 1024 + lane * 4);
      const uint32_t sb = *reinterpret_cast<const uint32_t*>(gb + 1024 + lane * 4);
      uint4 qa[2], qb[2];
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        qa[jj] = *reinterpret_cast<const uint4*>(ga + jj * 512 + lane * 16);
        qb[jj] = *reinterpret_cast<const uint4*>(gb + jj * 512 + lane * 16);
      }
      constexpr int GS = NV >= 48 ? 2 : 4;
#pragma unroll
      for (int jj = 0; jj < 2; jj++) {
        const uint32_t Sga = scale2(sa, 2 * jj), Sha = scale2(sa, 2 * jj + 1);
        const uint32_t Sgb = scale2(sb, 2 * jj), Shb = scale2(sb, 2 * jj + 1);
#pragma unroll
        for (int s0 = 0; s0 < 4; s0 += GS) {
          uint32_t A[GS][8];
#pragma unroll
          for (int uu = 0; uu < GS; uu++) {
            dequant(sel4(qa[jj], s0 + uu), Sga, Sha, A[uu][0], A[uu][1], A[uu][2], A[uu][3]);
            dequant(sel4(qb[jj], s0 + uu), Sgb, Shb, A[uu][4], A[uu][5], A[uu][6], A[uu][7]);
          }
          wg_fence();
#pragma unroll
          for (int uu = 0; uu < GS; uu++) {
            const uint64_t desc = d0 + (uint64_t)((((4 * jj + s0 + uu) * (NV / 8) * 256) >> 4));
            wgmma<NV>(acc0, A[uu][0], A[uu][1], A[uu][2], A[uu][3], desc);
            wgmma<NV>(acc1, A[uu][4], A[uu][5], A[uu][6], A[uu][7], desc);
          }
          wg_commit();
          wg_wait<1>();
          if (MODE == 2 && jj == 0 && s0 == 0 && st > 0)  // the previous stage's last group is complete
            mbar_arrive_lane0(bars_s + (NSLOT + (n - 1) % NSLOT) * 8, lane);
        }
      }
      if (MODE != 2 && MODE != 3) wg_wait<0>();
      if (MODE == 0 || MODE == 7) mbar_arrive_lane0(bars_s + (NSLOT + slot) * 8, lane);
    }
    if (MODE == 2 || MODE == 3) wg_wait<0>();
    if (MODE == 2) mbar_arrive_lane0(bars_s + (NSLOT + (u * NST + NST - 1) % NSLOT) * 8, lane);
#pragma unroll
    for (int i = 0; i < NV / 2; i++) tot += acc0[i] + acc1[i];
  }
  const long long t1 = clock64();
  if (MODE == 7 && warp == 0) {
    if (lane == 0) { *reinterpret_cast<volatile int*>(ring + NSLOT * STAGE + 3 * NSLOT * 8 + 8) = 1; }
    mbar_arrive_lane0(bars_s + 3 * NSLOT * 8, lane);
  }
  if (lane == 0) cyc[blockIdx.x * 8 + warp] = t1 - t0;
  out[blockIdx.x * 256 + threadIdx.x] = tot;
}
template <int NV, int MODE> void L(const uint8_t* s, int units, long long* c, float* o, int grid) {
  const int smem = NSLOT * STAGE + 3 * NSLOT * 8 + 16;
  cudaFuncSetAttribute(wloop<NV, MODE>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  wloop<NV, MODE><<<grid, 384, smem>>>(s, units, c, o);
}
template <int NV> void LN(int mode, const uint8_t* s, int units, long long* c, float* o, int grid) {
  if (mode == 0) L<NV, 0>(s, units, c, o, grid);
  if (mode == 1) L<NV, 1>(s, units, c, o, grid);
  if (mode == 2) L<NV, 2>(s, units, c, o, grid);
  if (mode == 3) L<NV, 3>(s, units, c, o, grid);
  if (mode == 4) L<NV, 4>(s, units, c, o, grid);
  if (mode == 5) L<NV, 5>(s, units, c, o, grid);
  if (mode == 6) L<NV, 6>(s, units, c, o, grid);
  if (mode == 7) L<NV, 7>(s, units, c, o, grid);
}
void run(torch::Tensor src, int64_t nv, int64_t mode, int64_t units, torch::Tensor cyc, torch::Tensor out, int64_t grid) {
  const uint8_t* s = src.data_ptr<uint8_t>(); long long* c = (long long*)cyc.data_ptr(); float* o = out.data_ptr<float>();
  if (nv == 16) LN<16>(mode, s, units, c, o, grid);
  if (nv == 32) LN<32>(mode, s, units, c, o, grid);
  if (nv == 48) LN<48>(mode, s, units, c, o, grid);
  if (nv == 64) LN<64>(mode, s, units, c, o, grid);
}
'''


BWSS_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ uint64_t pol(int hint) {
  uint64_t p;
  if (hint == 1) asm volatile("createpolicy.fractional.L2::evict_first.b64 %0, 1.0;" : "=l"(p));
  else if (hint == 3) asm volatile("createpolicy.fractional.L2::evict_normal.b64 %0, 1.0;" : "=l"(p));
  else asm volatile("createpolicy.fractional.L2::evict_unchanged.b64 %0, 1.0;" : "=l"(p));
  return p;
}
__device__ __forceinline__ void tma(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar, uint64_t p, int hint) {
  if (hint == 0)
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
  else
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes.L2::cache_hint [%0], [%1], %2, [%3], %4;" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar), "l"(p) : "memory");
}
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__global__ void stream(const uint8_t* buf, int nst, int stage, int slots, int pattern, int hint, int tsz, unsigned long long* tr) {
  extern __shared__ __align__(128) unsigned char sm[];
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t bars = base + slots * stage;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  const int G = gridDim.x, b = blockIdx.x;
  if (threadIdx.x == 0) {
    for (int s = 0; s < slots; s++) { mbar_init(bars + s * 8, 1); mbar_init(bars + (slots + s) * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const uint64_t p = pol(hint);
  auto chunk = [&](int i) -> const uint8_t* {
    if (pattern == 1) return buf + ((size_t)i * G + b) * stage;
    if (pattern == 2) { const int h = i & 1; return buf + ((size_t)b * 2 + h) * ((size_t)nst / 2 * stage) + (size_t)(i >> 1) * stage; }
    return buf + ((size_t)b * nst + i) * stage;
  };
  if (warp == 0 && lane == 0) {
    for (int i = 0; i < nst; i++) {
      const int s = i % slots;
      mbar_wait(bars + (slots + s) * 8, ((i / slots) & 1) ^ 1);
      mbar_expect_tx(bars + s * 8, stage);
      for (int off = 0; off < stage; off += tsz) tma(base + s * stage + off, chunk(i) + off, min(tsz, stage - off), bars + s * 8, p, hint);
    }
  } else if (warp == 1 && lane == 0) {
    for (int i = 0; i < nst; i++) {
      const int s = i % slots;
      mbar_wait(bars + s * 8, (i / slots) & 1);
      if (i < 64) tr[b * 64 + i] = gtime();
      mbar_arrive(bars + (slots + s) * 8);
    }
  }
}
void run(torch::Tensor buf, int nst, int stage, int slots, int pattern, int hint, int tsz, torch::Tensor tr) {
  const int smem = slots * stage + 2 * slots * 8;
  cudaFuncSetAttribute(stream, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  stream<<<132, 64, smem, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)buf.data_ptr(), nst, stage, slots, pattern, hint, tsz, (unsigned long long*)tr.data_ptr());
}
"""
BWSS_CPP = "void run(torch::Tensor buf, int nst, int stage, int slots, int pattern, int hint, int tsz, torch::Tensor tr);"
DEPTH_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ void mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
__device__ __forceinline__ void tma_load(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" ::"r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory"); }
__device__ __forceinline__ unsigned long long gtime() { unsigned long long t; asm volatile("mov.u64 %0, %globaltimer;" : "=l"(t)); return t; }
__device__ volatile int g_stop;
__global__ void stream(const uint8_t* buf, long long per_sm, int stage, int slots, const int4* hot, const int4* cold,
                       unsigned long long* tr, unsigned* lat, int nprobe, int pfd) {
  extern __shared__ __align__(128) unsigned char sm[];
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t bars = base + slots * stage;
  __shared__ int done;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    done = 0;
    for (int s = 0; s < slots; s++) { mbar_init(bars + s * 8, 1); mbar_init(bars + (slots + s) * 8, 1); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  const long long n = per_sm / stage;
  const uint8_t* my = buf + (long long)blockIdx.x * per_sm;
  if (warp == 0 && lane == 0) {
    tr[blockIdx.x * 2 + 0] = gtime();
    if (pfd > 0)
      for (long long j = 0; j < pfd && j < n; j++)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(my + j * stage), "r"(stage) : "memory");
    for (long long i = 0; i < n; i++) {
      const int s = i % slots; const uint32_t par = ((i / slots) & 1) ^ 1;
      mbar_wait(bars + (slots + s) * 8, par);
      if (pfd > 0 && i + pfd < n)
        asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" ::"l"(my + (i + pfd) * stage), "r"(stage) : "memory");
      mbar_expect_tx(bars + s * 8, stage);
      for (int off = 0; off < stage; off += 18432) tma_load(base + s * stage + off, my + i * stage + off, min(18432, stage - off), bars + s * 8);
    }
  } else if (warp == 1 && lane == 0) {
    for (long long i = 0; i < n; i++) {
      const int s = i % slots; const uint32_t par = (i / slots) & 1;
      mbar_wait(bars + s * 8, par);
      mbar_arrive(bars + (slots + s) * 8);
    }
    tr[blockIdx.x * 2 + 1] = gtime();
    *(volatile int*)&done = 1;
  } else if (warp == 2 && lane == 0) {
    const unsigned long long t0 = gtime();
    int k = 0;
    while (k < nprobe && !*(volatile int*)&done) {
      unsigned long long ts = gtime();
      if (ts - t0 < 3000 + 1500ull * k) continue;
      const int4* hp = hot + (blockIdx.x * 64 + k) * 8;
      const int4* cp = cold + (blockIdx.x * 64 + k) * 8;
      int4 v;
      unsigned long long a = gtime();
      asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(hp) : "memory");
      if (v.x == 12345) lat[0] = 1;
      unsigned long long b = gtime();
      asm volatile("ld.global.cg.v4.s32 {%0,%1,%2,%3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(cp) : "memory");
      if (v.x == 12345) lat[0] = 1;
      unsigned long long c = gtime();
      lat[(blockIdx.x * 64 + k) * 2 + 0] = (unsigned)(b - a);
      lat[(blockIdx.x * 64 + k) * 2 + 1] = (unsigned)(c - b);
      k++;
    }
  }
}
void run(torch::Tensor buf, long long per_sm, int stage, int slots, torch::Tensor hot, torch::Tensor cold, torch::Tensor tr, torch::Tensor lat, int nprobe, int pfd) {
  const int smem = slots * stage + 2 * slots * 8;
  cudaFuncSetAttribute(stream, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  stream<<<132, 96, smem, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)buf.data_ptr(), per_sm, stage, slots,
     (const int4*)hot.data_ptr(), (const int4*)cold.data_ptr(), (unsigned long long*)tr.data_ptr(), (unsigned*)lat.data_ptr(), nprobe, pfd);
}
"""


def _lab_build(tag, flags):
    try:
        if tag == "cc":
            _LAB_MODS[tag] = None  # analyzer only (_lab_cc), nothing to build
            return
        if tag == "clk":
            _LAB_MODS[tag] = load_inline("@LAB_NAME@_clk", cpp_sources=CLK_CPP, cuda_sources=CLK_SRC, functions=["alu", "dram", "aloop", "tmas", "tmasx"],
                                         verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
            return
        if tag == "bwss":
            _LAB_MODS[tag] = load_inline("@LAB_NAME@_bwss", cpp_sources=BWSS_CPP, cuda_sources=BWSS_SRC, functions=["run"],
                                         verbose=False, extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
            return
        if tag == "depth":
            _LAB_MODS[tag] = load_inline("@LAB_NAME@_depth", cpp_sources="void run(torch::Tensor buf, long long per_sm, int stage, int slots, torch::Tensor hot, torch::Tensor cold, torch::Tensor tr, torch::Tensor lat, int nprobe, int pfd);",
                                         cuda_sources=DEPTH_SRC, functions=["run"], verbose=False,
                                         extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
            return
        if tag == "wloop":
            _LAB_MODS[tag] = load_inline("@LAB_NAME@_wloop", cpp_sources="void run(torch::Tensor src, int64_t nv, int64_t mode, int64_t units, torch::Tensor cyc, torch::Tensor out, int64_t grid);",
                                         cuda_sources=WLOOP_SRC, functions=["run"], verbose=False,
                                         extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
            return
        src = CUDA_SRC
        for f in flags:
            if f.startswith("SRC:"):
                lines = src.splitlines(keepends=True)
                for i1, i2, txt in sorted(_ALT_PATCH[f[4:]], key=lambda x: -x[0]):
                    lines[i1:i2] = [txt]
                src = "".join(lines)
        fl = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"] + BASE_FLAGS + \
             [f for f in flags if f.startswith("-")]
        tr = "-DMOE_TRACE" in fl
        wd = "-DMOE_WD" in fl
        ab = "-DMOE_AB" in fl
        lb = "-DMOE_LB" in fl
        _bf16pw = "__nv_bfloat16 pw[HD]" in src
        _LAB_MODS[tag] = load_inline("@LAB_NAME@_" + tag, cpp_sources=CPP_SRC + (TRACE_CPP if tr else "") +
                                     ("\ntorch::Tensor get_wd();\ntorch::Tensor get_wd2();\nvoid clear_wd();\n" if wd else "") +
                                     ("\ntorch::Tensor get_ab();\n" if ab else "") +
                                     ("\ntorch::Tensor get_lb();\nvoid clear_lb();\n" if lb else ""),
                                     cuda_sources=src + (TRACE_CU if tr else "") + (_AB_CU if ab else "") + (_LB_CU if lb else ""),
                                     functions=["moe_forward"] + (["get_trace"] if tr else []) +
                                     (["get_wd", "get_wd2", "clear_wd"] if wd else []) + (["get_ab"] if ab else []) +
                                     (["get_lb", "clear_lb"] if lb else []),
                                     extra_cuda_cflags=fl, verbose=False)
        if _bf16pw:
            _BF16PW.add(id(_LAB_MODS[tag]))
        if "-DCSC" in fl:
            _CSCM.add(id(_LAB_MODS[tag]))  # compressed-scale weights (tools/patch_csc.py): state w1c / w2c
    except Exception as ex:  # diagnostics only
        _LAB_MODS[tag] = ex


_AB_CU = r"""
torch::Tensor get_ab() {
  auto t = torch::zeros({132 * 8 * 6}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_ab, sizeof(long long) * 132 * 8 * 6, 0, cudaMemcpyDeviceToDevice);
  return t;
}
"""


_LB_CU = r"""
torch::Tensor get_lb() {
  auto t = torch::zeros({132 * 8 * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_lb, sizeof(long long) * 132 * 8 * 8, 0, cudaMemcpyDeviceToDevice);
  return t;
}
void clear_lb() {
  static long long z[132 * 8 * 8];
  cudaMemcpyToSymbol(g_lb, z, sizeof(z));
}
"""


def _lab_lb(mod, state, flush, tag):
    for name, (bs, counts) in _DIAG_COUNTS.items():
        d = _diag_inputs(bs, counts, "cuda")
        for _ in range(2):
            _lab_call(mod, d, state)
        torch.cuda.synchronize()
        mod.clear_lb()
        flush.sum()
        torch.cuda.synchronize()
        _lab_call(mod, d, state)
        torch.cuda.synchronize()
        g = mod.get_lb().view(132, 8, 8).cpu().double()
        n1, c1, n2, w2, r2, tr2, fh = (g[:, :, i].sum().item() for i in range(7))
        nw = 132 * 8
        print(f"{tag} {name:4s} load_b per warp: x {n1 / nw:4.1f} calls x {c1 / max(n1, 1):5.0f} cyc | inter {n2 / nw:4.1f} calls x "
              f"(ready-wait {w2 / max(n2, 1):5.0f} + rows {r2 / max(n2, 1):5.0f}) cyc, retries/call {tr2 / max(n2, 1):.2f}, "
              f"flag set at entry {fh / max(n2, 1):.2f} | total {(c1 + w2 + r2) / nw / 1780:.2f} us/warp", flush=True)


def _lab_ab(mod, state, flush, tag):
    for name, (bs, counts) in _DIAG_COUNTS.items():
        d = _diag_inputs(bs, counts, "cuda")
        for _ in range(2):
            _lab_call(mod, d, state)
        torch.cuda.synchronize()
        flush.sum()
        torch.cuda.synchronize()
        _lab_call(mod, d, state)
        torch.cuda.synchronize()
        g = mod.get_ab().view(132, 8, 6).cpu().double()
        units = g[:, :, 4].sum().item()
        if units <= 0:
            continue
        per = [g[:, :, i].sum().item() / units for i in range(4)]
        upw = g[:, :, 4].median().item()
        print(f"{tag} {name:4s} A unit cycles: wait {per[0]:5.0f} load_b {per[1]:5.0f} mma {per[2]:5.0f} post {per[3]:5.0f} | "
              f"sum {sum(per):5.0f} | A units/warp {upw:.0f}", flush=True)


def _lab_start():
    import threading
    ths = [threading.Thread(target=_lab_build, args=(t, f)) for t, f in LAB_VARIANTS]
    for th in ths:
        th.start()
    return ths


def _lab_rr(tag):
    for t, f in LAB_VARIANTS:
        if t == tag:
            return 1 if "RR1" in f else 0
    return 0


_BF16PW = set()  # modules built from sources that take post_norm_w as bf16 (v82+)
_CSCM = set()  # modules built with -DCSC (read state["w1c"] / state["w2c"])


def _lab_call(mod, data, state, rr=0):
    cfg = data["config"]
    x = data["hidden_states"].contiguous()
    out = torch.empty((x.shape[0], 4096), dtype=torch.bfloat16, device=x.device)
    pw = state["postw"]
    if id(mod) in _BF16PW and pw.dtype != torch.bfloat16:
        if "postw_b" not in state:
            state["postw_b"] = (pw.float() - 1.0).to(torch.bfloat16).contiguous()
        pw = state["postw_b"]
    elif id(mod) not in _BF16PW and pw.dtype == torch.bfloat16:
        if "postw_f" not in state:
            state["postw_f"] = (1.0 + pw.float()).contiguous()
        pw = state["postw_f"]
    extra = (state["prevr"],) if "prevr" in state else ()  # v107+: route record per inter / zbuf copy
    mod.moe_forward(x, data["topk_ids"].contiguous(), data["topk_weights"].contiguous(), cfg["local_start"],
                    state["w1c" if id(mod) in _CSCM else "w1"], state["w2c" if id(mod) in _CSCM else "w2"],
                    state["gs1"], state["gs2"], pw, state["inter"],
                    state["zbuf"], out, state["ctrl"], state["xp"], state["ip"], *extra,
                    int(os.environ.get("LAB_GRID", "0") or 0) or state["grid"], rr)  # LAB_GRID: H200 emulation (local)
    return out


def _lab_only(tag):
    # a variant flag ONLY:a+b+c limits its analyzers (timelines) to those shapes (the run log keeps 16,000 characters)
    for t, f in LAB_VARIANTS:
        if t == tag:
            for x in f:
                if x.startswith("ONLY:"):
                    return set(x[5:].split("+"))
    return None


def _lab_timeline(mod, state, flush, tag):
    _only = _lab_only(tag)
    for name, bs, counts, d in _all_shapes():
        if _only is not None and name not in _only:
            continue
        if _only is None and (name in _JL_SEEDS or name.startswith("W")):
            continue  # judge-like / W-only shapes only when named (ONLY:...)
        for _ in range(2):
            _lab_call(mod, d, state)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _lab_call(mod, d, state)
        ev = []
        # back to back like the judge's loop (no host sync between replays: the SM clock stays at its loaded value,
        # ~1.97 GHz on the H200; a sync per replay let it drop to ~1.77-1.80); the trace is the last replay's
        evs = []
        for rep in range(8):
            flush.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); g.replay(); b.record()
            evs.append((a, b))
        torch.cuda.synchronize()
        ev = [a.elapsed_time(b) * 1e3 for a, b in evs[2:]]
        tr = mod.get_trace().view(132, 128).cpu().long()
        t0 = int(tr[:, 0][tr[:, 0] > 0].min())

        def col(i):
            v = tr[:, i]
            v = v[v > 0]
            return (v - t0).double() / 1000.0 if v.numel() else None

        def mm(i, full=False):
            c = col(i)
            if c is None:
                return "-"
            return f"{c.min():.1f}/{c.median():.1f}/{c.max():.1f}" if full else f"{c.median():.1f}"
        def cmax(i):
            c = col(i)
            return f"{c.max():.1f}" if c is not None and c.numel() and c.max() > 0 else "-"
        okc = (tr[:, 124] > 0) & (tr[:, 125] > tr[:, 124]) & (tr[:, 7] > tr[:, 0]) & (tr[:, 0] >= t0)
        ghz = ((tr[:, 125] - tr[:, 124]).double() / (tr[:, 7] - tr[:, 0]).double())[okc]
        gs = f"{ghz.median().item():.3f}" if ghz.numel() else "-"
        _evl = (f"{tag} {name:4s} ev {min(ev):6.1f} | routed {mm(1)} TMA0 {mm(110)} data0 {mm(2)} U0 {mm(10)} | W2data {mm(3, True)} | "
                f"done {mm(5, True)} | red {cmax(4)} | c126 {cmax(126)} c127 {cmax(127)} | comb {mm(6, True)} | end {mm(7, True)} | GHz {gs}")
        print(_evl, flush=True)
        if _only is not None:
            _LAB_KEY.append("key " + _evl)
        if tag.startswith("ft") and int(tr[:, 90].max()) >= t0:  # fine startup trace (tools/mkft.py): this run's stamps only
            def fm(i):
                v = tr[:, i]
                v = v[v >= t0]
                return f"{(v - t0).double().median().item() / 1000.0:.2f}" if v.numel() else "-"
            ftl = " ".join(f"{nm} {fm(i)}" for i, nm in [(90, "idsIss"), (91, "sync1"), (92, "idsIn"), (93, "cnt"), (94, "bo<"),
                                                       (102, "rk"), (103, "eb"), (104, "tma<"), (111, "TMA0"), (95, "bo>"), (105, "cr<"), (106, "cr>"), (115, "tma1"), (96, "cpaw1"), (112, "pairs"), (1, "sync"),
                                                       (97, "prod"), (98, "load"), (99, "ldesc0"), (113, "cloop"), (100, "B0"),
                                                       (10, "U0"), (101, "red0"), (11, "U1"), (12, "U2"), (13, "U3"), (14, "U4")])
            print(f"{tag} {name:4s} ft {ftl}", flush=True)
            _LAB_KEY.append(f"key {tag} {name:4s} ft {ftl}")
        st = " ".join(f"{nm} {mm(i, True)}" for i, nm in [(111, "eTMA"), (112, "pairs"), (113, "cloop"), (114, "ld0")] if col(i) is not None)
        if st:
            print(f"{tag} {name:4s} startup {st}", flush=True)
        ho = " ".join(f"{nm} {mm(i, True)}" for i, nm in [(3, "w2desc"), (50, "w2lb0"), (51, "w2rdy"), (52, "w2rows"), (56, "rdy_o0"),
                                                         (57, "rdy_o1"), (58, "rdy_o2")] if col(i) is not None)
        if col(50) is not None:
            print(f"{tag} {name:4s} handoff {ho}", flush=True)
        done = tr[:, 5]
        ok = done > 0
        if ok.any():
            dv = (done - t0).double() / 1000.0
            hasw = (tr[:, 122] + tr[:, 123]) > 0
            late = sorted([(float(dv[b]), b) for b in range(132) if ok[b]], reverse=True)[:4]
            lw = " ".join(f"c{b}:{t:.1f}(i{int(tr[b, 120])}/{int(tr[b, 121])} w{int(tr[b, 122])}/{int(tr[b, 123])})" for t, b in late)
            mw = dv[ok & hasw].median().item() if (ok & hasw).any() else float("nan")
            mn = dv[ok & ~hasw].median().item() if (ok & ~hasw).any() else float("nan")
            gaps = []
            for b in range(132):
                ts = [int(tr[b, 10 + k]) for k in range(60) if tr[b, 10 + k] > 0]
                if len(ts) > 2:
                    dd = [(ts[k + 1] - ts[k]) / 1000 for k in range(len(ts) - 1)]
                    gaps.append(max(dd))
            gaps.sort()
            gm = f"{gaps[len(gaps) // 2]:.1f}/{gaps[-1]:.1f}" if gaps else "-"
            print(f"{tag} {name:4s} late {lw} | done med W-CTAs {mw:.1f} others {mn:.1f} | max item gap med/max {gm}", flush=True)
            # per-CTA phase split at the first phase-1 descriptor (slot 3): unit rate per phase and the handoff item
            p0r, hof, p1r, n1s, ends = [], [], [], [], []
            for b in range(132):
                ts = [(int(tr[b, 10 + k]) - t0) / 1000 for k in range(100) if tr[b, 10 + k] >= t0]
                w2 = (int(tr[b, 3]) - t0) / 1000 if tr[b, 3] >= t0 else None
                d0 = (int(tr[b, 2]) - t0) / 1000 if tr[b, 2] >= t0 else None
                if not ts or w2 is None or d0 is None:
                    continue
                i0 = [t for t in ts if t <= w2]
                i1 = [t for t in ts if t > w2]
                if len(i0) >= 2:
                    p0r.append((i0[-1] - d0) / len(i0))
                if i0 and i1:
                    hof.append(i1[0] - i0[-1])
                if len(i1) >= 2:
                    p1r.append((i1[-1] - i1[0]) / (len(i1) - 1))
                n1s.append(len(i1))
                ends.append(ts[-1])
            def q(v):
                v = sorted(v)
                return f"{v[len(v) // 2]:.2f}/{v[-1]:.2f}" if v else "-"
            print(f"{tag} {name:4s} phases: unit us ph0 {q(p0r)} | handoff item {q(hof)} | ph1 {q(p1r)} | ph1 items {q(n1s)} | "
                  f"last item {q(ends)}", flush=True)
            if "ws" in tag and name in ("d1", "v1", "d16n", "d32n", "d16", "d32"):
                # per consumer warp totals over A units (MOE_WS): data wait, B load, stage_mma, post (us, mean over CTAs)
                import statistics as _st
                cols = []
                for w_ in range(8):
                    vals = [[int(tr[b, 10 + 4 * w_ + q]) / 1000.0 for b in range(132)] for q in range(4)]
                    cols.append([_st.median(v) for v in vals])
                pe = [_st.median([int(tr[b, 50 + w_]) / 1000.0 for b in range(132)]) for w_ in range(8)]
                print(f"{tag} {name:4s} per-warp pempty wait inside post (us): " + " ".join(f"w{w_}:{v:.1f}" for w_, v in enumerate(pe)), flush=True)
                print(f"{tag} {name:4s} per-warp (data wait/B/mma/post us): " + " | ".join(
                    f"w{w_}:{c[0]:.1f}/{c[1]:.1f}/{c[2]:.1f}/{c[3]:.1f}" for w_, c in enumerate(cols)), flush=True)
            if "rt" in tag and name in ("d1", "v1", "d16n", "d32n", "d16", "d32", "v16", "v32"):
                # reducer per unit (MOE_RT builds): end | pfull wait | sum + release | epilogue (32 ns units)
                T34 = (1 << 34) - 1
                agg = {"n": 0, "dur": 0.0, "pf": 0.0, "sm": 0.0, "ep": 0.0}
                eps = []
                for b in range(132):
                    prev = None
                    for k in range(100):
                        v = int(tr[b, 10 + k])
                        if v == 0:
                            break
                        te = (v >> 30) & T34
                        pf, sm, ep = ((v >> 20) & 1023) * 0.032, ((v >> 10) & 1023) * 0.032, (v & 1023) * 0.032
                        if prev is not None:
                            du = ((te - prev) & T34) / 1000.0
                            if du > 50:
                                break
                            agg["n"] += 1; agg["dur"] += du; agg["pf"] += pf; agg["sm"] += sm; agg["ep"] += ep
                            eps.append(ep)
                        prev = te
                if agg["n"]:
                    n_ = agg["n"]
                    eps.sort()
                    _ln = (f"{tag} {name:4s} reducer units {n_}: mean period {agg['dur']/n_:.2f} us = pfull wait {agg['pf']/n_:.2f} + sum "
                           f"{agg['sm']/n_:.2f} + epilogue {agg['ep']/n_:.2f} (epilogue p50 {eps[len(eps)//2]:.2f} p90 {eps[int(len(eps)*0.9)]:.2f} max {eps[-1]:.2f})")
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
            if "wt" in tag and name in ("d16", "d16n", "d32", "d32n", "v16", "v32", "J128", "J256"):
                # MOE_WT: per stage of each CTA's first W unit (warp 0): full-barrier wait | compute (clock64 cycles)
                _byn = {}
                for b in range(132):
                    _nv = int(tr[b, 92])
                    if _nv not in (16, 32, 48, 64):
                        continue
                    for _st in range(2, 32):
                        _v = int(tr[b, 60 + _st])
                        if _v <= 0:
                            continue
                        _byn.setdefault(_nv, []).append(((_v >> 20) & 0xFFFFF, _v & 0xFFFFF))
                if _byn:
                    def _q(xs, f):
                        xs = sorted(xs)
                        return xs[min(len(xs) - 1, int(f * len(xs)))]
                    _ln = f"{tag} {name:4s} W stages (first W unit, warp 0, stages 2-31; cycles): " + " | ".join(
                        f"N{nv}: n {len(v)} wait p50 {_q([a for a, _ in v], 0.5)} p90 {_q([a for a, _ in v], 0.9)} mean "
                        f"{sum(a for a, _ in v) / len(v):.0f}, compute p50 {_q([c for _, c in v], 0.5)} mean {sum(c for _, c in v) / len(v):.0f}"
                        for nv, v in sorted(_byn.items()))
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
            if "wu" in tag and name in ("d16", "d16n", "d32", "d32n", "v16", "v32", "J128", "J256", "W16a", "W32a", "W48a"):
                # MOE_WU (sub_v128wu): per W unit of warp 0 (first 8 per CTA): unit start | stage-0 data | loop end |
                # epilogue end | post end (globaltimer), meta nv | kind << 8; plus the first unit's stages 0-1 (MOE_WT)
                import statistics as _st
                _cls = {}
                for b in range(132):
                    for k in range(8):
                        _t = [int(tr[b, 10 + 5 * k + j]) for j in range(5)]
                        _m = int(tr[b, 50 + k])
                        if _m <= 0 or min(_t) < t0 or max(_t) - t0 > 10 ** 7:
                            continue
                        _cls.setdefault((((_m >> 8) & 15), _m & 255), []).append(
                            [(_t[1] - _t[0]) / 1000.0, (_t[2] - _t[1]) / 1000.0, (_t[3] - _t[2]) / 1000.0, (_t[4] - _t[3]) / 1000.0, (_t[4] - _t[0]) / 1000.0])
                # the W loop's own clock: clock64 at stage-0 data / loop end (slots 93 + 2k, 94 + 2k) over the same span in ns
                _gz = {}
                for b in range(132):
                    for k in range(8):
                        _m = int(tr[b, 50 + k])
                        c0_, c1_ = int(tr[b, 93 + 2 * k]), int(tr[b, 94 + 2 * k])
                        n0_, n1_ = int(tr[b, 10 + 5 * k + 1]), int(tr[b, 10 + 5 * k + 2])
                        if _m <= 0 or c1_ <= c0_ or n1_ <= n0_ or n1_ - n0_ > 10 ** 6:
                            continue
                        _gz.setdefault((((_m >> 8) & 15), _m & 255), []).append((c1_ - c0_) / (n1_ - n0_))
                if _gz:
                    _ln = f"{tag} {name:4s} W-loop clock (GHz, p10/p50/p90): " + " | ".join(
                        f"{'W13' if _k == 3 else 'W2'} N{_nv} n{len(_v)} {sorted(_v)[len(_v) // 10]:.3f}/{sorted(_v)[len(_v) // 2]:.3f}/{sorted(_v)[len(_v) * 9 // 10]:.3f}"
                        for (_k, _nv), _v in sorted(_gz.items()))
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
                _parts = []
                for (_k, _nv), _v in sorted(_cls.items()):
                    _md = [_st.median([x[i] for x in _v]) for i in range(5)]
                    _parts.append(f"{'W13' if _k == 3 else 'W2'} N{_nv} n{len(_v)}: s0 {_md[0]:.2f} loop {_md[1]:.2f} ({_md[1] * 1000 / 31:.0f} ns/st) "
                                  f"epi {_md[2]:.2f} post {_md[3]:.2f} tot {_md[4]:.2f}")
                if _parts:
                    _ln = f"{tag} {name:4s} W units (us, median): " + " | ".join(_parts)
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
                _s01 = {}
                for b in range(132):
                    _nv = int(tr[b, 92])
                    for _st2 in (0, 1, 2):
                        _v = int(tr[b, 60 + _st2])
                        if _v > 0 and _nv in (16, 32, 48, 64):
                            _s01.setdefault((_nv, _st2), []).append(((_v >> 20) & 0xFFFFF, _v & 0xFFFFF))
                if _s01:
                    _ln = f"{tag} {name:4s} first W unit stages 0-2 (wait/compute cycles, median): " + " | ".join(
                        f"N{nv} s{st}: {_st.median([a for a, _ in v]):.0f}/{_st.median([c for _, c in v]):.0f}" for (nv, st), v in sorted(_s01.items()))
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
            if "wx" in tag:
                # MOE_WX: per W unit of warp 0 (first 8 per CTA): stage waits / computes summed over the unit's 32 stages
                # (clock64, slot 60 + k), with the unit's kind / N (slot 50 + k) and start (globaltimer, slot 10 + 5 k)
                import statistics as _st
                _wx = {}
                _t1 = 0
                for b in range(132):
                    for k in range(8):
                        _m, _v, _ts = int(tr[b, 50 + k]), int(tr[b, 60 + k]), int(tr[b, 10 + 5 * k])
                        if _m <= 0 or _v <= 0 or _ts < t0 or _ts - t0 > 10 ** 7:
                            continue
                        _t1 = max(_t1, _ts - t0)
                        _wx.setdefault((((_m >> 8) & 15), _m & 255), []).append(((_v >> 32) / 32.0, (_v & 0xFFFFFFFF) / 32.0, k, (_ts - t0) / 1000.0))
                _parts = []
                for (_k, _nv), _v in sorted(_wx.items()):
                    _e = [x for x in _v if x[3] < _t1 / 2000.0]
                    _l = [x for x in _v if x[3] >= _t1 / 2000.0]
                    _f = lambda xs, i: _st.median([x[i] for x in xs]) if xs else float('nan')
                    _parts.append(f"{'W13' if _k == 3 else 'W2'} N{_nv} n{len(_v)} wait/comp {_f(_v, 0):.0f}/{_f(_v, 1):.0f} "
                                  f"(1st unit {_f([x for x in _v if x[2] == 0], 0):.0f}/{_f([x for x in _v if x[2] == 0], 1):.0f}, "
                                  f"later {_f([x for x in _v if x[2] > 0], 0):.0f}/{_f([x for x in _v if x[2] > 0], 1):.0f}; "
                                  f"early half {_f(_e, 0):.0f}/{_f(_e, 1):.0f} late {_f(_l, 0):.0f}/{_f(_l, 1):.0f})")
                if _parts:
                    _ln = f"{tag} {name:4s} W stage cycles per unit (median per stage, wait/compute): " + " | ".join(_parts)
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
            if "wsc" in tag and name in ("d1", "v1", "d16n", "d32n", "d16", "d32", "v16", "v32"):
                # MOE_WSC: per phase, same-run A items: stage_mma cycles / ns and whole-item cycles / ns (sum over warps)
                _q = [[0.0] * 5 for _ in range(2)]
                for b in range(132):
                    for w_ in range(8):
                        for ph_ in range(2):
                            for k_ in range(5):
                                _q[ph_][k_] += float(int(tr[b, 10 + 10 * w_ + 5 * ph_ + k_]))
                _parts = []
                for ph_ in range(2):
                    mc, mt, ic, it_, n_ = _q[ph_]
                    if n_ > 0 and mt > 0 and it_ > 0:
                        _parts.append(f"ph{ph_}: items/CTA {n_ / 8 / 132:.1f} item {it_ / n_:.0f} ns {ic / n_:.0f} cyc ({ic / it_:.3f} GHz)"
                                      f" mma {mt / max(n_, 1):.0f} ns {mc / max(n_, 1):.0f} cyc ({mc / mt:.3f} GHz)")
                _ln = f"{tag} {name:4s} same-run A items: " + " | ".join(_parts)
                print(_ln, flush=True)
                _LAB_KEY.append("key " + _ln)
            if "ws" in tag and "wsc" not in tag and name in ("d1", "v1", "d16n", "d32n", "d16", "d32", "v16", "v32"):
                # per A item means (sub_v128ws: slot 60 + w = A items of warp w): data wait, B, stage_mma + arrive, post (ns)
                _tot = [[0.0] * 5 for _ in range(8)]
                for b in range(132):
                    for w_ in range(8):
                        _n = int(tr[b, 60 + w_])
                        if _n <= 0 or _n > 1000:
                            continue
                        for q_ in range(4):
                            _tot[w_][q_] += int(tr[b, 10 + 4 * w_ + q_])
                        _tot[w_][4] += _n
                _ln = f"{tag} {name:4s} per A item (ns, dw/B/mma/post): " + " | ".join(
                    f"w{w_}:{_tot[w_][0] / max(_tot[w_][4], 1):.0f}/{_tot[w_][1] / max(_tot[w_][4], 1):.0f}/{_tot[w_][2] / max(_tot[w_][4], 1):.0f}/"
                    f"{_tot[w_][3] / max(_tot[w_][4], 1):.0f}" for w_ in range(8)) + f" | items/CTA {_tot[0][4] / 132:.1f}"
                print(_ln, flush=True)
                _LAB_KEY.append("key " + _ln)
            if "i2" in tag and name in ("d1", "d1x2", "v1", "d16", "d16n", "d32n", "d32", "v16", "v32", "J8", "J16", "J32", "J128", "J256"):
                # per-A-item breakdown (MOE_IT2 builds): end time (32 bits) | flags (ph1, key change) | data wait | B load |
                # partial-buffer wait (32 ns units)
                T32 = (1 << 32) - 1
                tot = {"n": 0, "slow": 0, "dur": 0.0, "dw": 0.0, "bl": 0.0, "pw": 0.0, "sdur": 0.0, "sdw": 0.0, "sbl": 0.0, "spw": 0.0}
                cls = {}  # (phase, key change, first-of-phase) -> [n, B sum, dw sum, slow n, dur sum]
                worst = []
                for b in range(132):
                    prev = None
                    seen1 = False
                    for k in range(100):
                        v = int(tr[b, 10 + k])
                        if v == 0:
                            break
                        te = (v >> 32) & T32
                        if (v & 0x3FFFFFFF) == 0x3FFFFFFF:  # W unit marker (IT2 builds): only its end time
                            prev = te
                            continue
                        fl = (v >> 30) & 3
                        dw, bl, pw = ((v >> 20) & 1023) * 0.032, ((v >> 10) & 1023) * 0.032, (v & 1023) * 0.032
                        if prev is not None:
                            du = ((te - prev) & T32) / 1000.0
                            if du > 50:
                                break
                            tot["n"] += 1; tot["dur"] += du; tot["dw"] += dw; tot["bl"] += bl; tot["pw"] += pw
                            if du > 1.5:
                                tot["slow"] += 1; tot["sdur"] += du; tot["sdw"] += dw; tot["sbl"] += bl; tot["spw"] += pw
                                worst.append((du, b, k, dw, bl, pw))
                            ph, kc = fl & 1, fl >> 1
                            first1 = ph == 1 and not seen1
                            key_ = (ph, kc, first1)
                            c_ = cls.setdefault(key_, [0, 0.0, 0.0, 0, 0.0])
                            c_[0] += 1; c_[1] += bl; c_[2] += dw; c_[3] += du > 1.5; c_[4] += du
                            if ph == 1:
                                seen1 = True
                        prev = te
                if tot["n"]:
                    n_ = tot["n"]
                    _ln = (f"{tag} {name:4s} items {n_} mean {tot['dur']/n_:.2f} us (data wait {tot['dw']/n_:.2f}, B {tot['bl']/n_:.2f}, "
                           f"post wait {tot['pw']/n_:.2f}) | slow (>1.5 us) {tot['slow']} = {tot['slow']/n_*100:.1f}%: sum/CTA "
                           f"{tot['sdur']/132:.1f} us (data wait {tot['sdw']/132:.1f}, B {tot['sbl']/132:.1f}, post wait {tot['spw']/132:.1f})")
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
                    _nm = {(0, 0, False): "ph0 same", (0, 1, False): "ph0 SWITCH", (1, 0, False): "ph1 same", (1, 1, False): "ph1 SWITCH",
                           (1, 1, True): "ph1 FIRST", (1, 0, True): "ph1 first(same)"}
                    _ln = f"{tag} {name:4s} B by class: " + " | ".join(
                        f"{_nm.get(k_, str(k_))} n/CTA {c_[0]/132:.1f} item {c_[4]/c_[0]:.2f} B {c_[1]/c_[0]:.2f} dw {c_[2]/c_[0]:.2f} "
                        f"Bsum/CTA {c_[1]/132:.2f} slow {c_[3]/132:.1f}" for k_, c_ in sorted(cls.items()))
                    print(_ln, flush=True)
                    _LAB_KEY.append("key " + _ln)
                    worst.sort(reverse=True)
                    print(f"{tag} {name:4s} worst items: " + " ".join(f"c{b}#{k}:{du:.1f}(dw {dw:.1f} B {bl:.1f} pw {pw:.1f})" for du, b, k, dw, bl, pw in worst[:6]), flush=True)
            if "it" in tag and "MOE_IT2" not in str(LAB_VARIANTS):
                # GPU-wide throughput over time: units (A item = 36 KB, W item = 16 units) binned by completion time
                # (each item's units spread evenly over its span: previous item end -> its end; the first from data0)
                _B = 2.0 if name.startswith("d1") else 4.0
                _segs = []
                for b in range(132):
                    _prev = (int(tr[b, 2]) - t0) / 1000.0 if tr[b, 2] >= t0 else None
                    for k in range(100):
                        v = int(tr[b, 10 + k])
                        if v < t0 or v - t0 > 5000000:
                            break
                        _te = ((v & ~7) - t0) / 1000.0
                        _u = 1 if (v & 7) <= 2 else 16
                        _ts = _prev if (_prev is not None and _prev < _te) else _te - 1e-3
                        _segs.append((_ts, _te, _u))
                        _prev = _te
                if _segs:
                    _nb = int(max(e for _, e, _ in _segs) / _B) + 1
                    _bins = [0.0] * _nb
                    for _ts, _te, _u in _segs:
                        _span = _te - _ts
                        _i0, _i1 = int(_ts / _B), min(int(_te / _B), _nb - 1)
                        for _i in range(_i0, _i1 + 1):
                            _lo, _hi = max(_ts, _i * _B), min(_te, (_i + 1) * _B)
                            if _hi > _lo:
                                _bins[_i] += _u * (_hi - _lo) / _span
                    _ln = f"{tag} {name:4s} aggbw TB/s per {_B:.0f} us: " + " ".join(f"{u_ * 36864 / (_B * 1e6):.2f}" for u_ in _bins)
                    print(_ln, flush=True)
                    _LAB_KEY.append(_ln)
            if "it" in tag and name in ("d16", "d32", "v16", "v32", "J16", "J32", "J128", "J256"):
                # kind-tagged item completions (MOE_IT builds): durations per kind, the latest / earliest CTAs' sequences
                KN = {1: "a", 2: "A", 3: "w", 4: "W"}
                _itn = any("-DMOE_ITN" in f for t2, f2 in LAB_VARIANTS if t2 == tag for f in f2)
                rows_ = []
                for b in range(132):
                    d0_ = (int(tr[b, 2]) - t0) / 1000 if tr[b, 2] >= t0 else None
                    its_ = []
                    for k in range(100):
                        v = int(tr[b, 10 + k])
                        if v < t0 or v - t0 > 5000000:
                            break
                        _k = v & 7
                        if _itn and _k >= 3:
                            _k = 100 * _k + 16 * (((v >> 3) & 3) + 1)  # 316 = w N16 ... 464 = W N64
                        its_.append((((v & ~(31 if _itn else 7)) - t0) / 1000, _k))
                    rows_.append((b, d0_, its_, (int(tr[b, 5]) - t0) / 1000))
                durs = {}
                for b, d0_, its_, dn in rows_:
                    prev = d0_
                    for t_, k in its_:
                        if prev is not None:
                            durs.setdefault(k, []).append(t_ - prev)
                        prev = t_
                def _kn(k):
                    return KN[k] if k in KN else (("w" if k < 400 else "W") + f"N{k % 100}" if k >= 300 else str(k))
                _ln = f"{tag} {name:4s} itemkinds: " + " | ".join(
                    f"{_kn(k)} n{len(v)} med {sorted(v)[len(v) // 2]:.2f} p90 {sorted(v)[int(len(v) * 0.9)]:.2f} max {max(v):.1f} sum/CTA {sum(v) / 132:.1f}"
                    for k, v in sorted(durs.items()))
                print(_ln, flush=True)
                _LAB_KEY.append(_ln)
                for b, d0_, its_, dn in sorted(rows_, key=lambda r: -r[3])[:3] + sorted(rows_, key=lambda r: r[3])[:2]:
                    seq, prev, run = [], d0_, None
                    for t_, k in its_:
                        du = t_ - prev if prev is not None else 0.0
                        prev = t_
                        if k in (1, 2):
                            if run and run[0] == k:
                                run[1] += 1; run[2] += du; run[3] = max(run[3], du)
                            else:
                                if run:
                                    seq.append(f"{KN[run[0]]}x{run[1]}:{run[2]:.1f}(max {run[3]:.1f})")
                                run = [k, 1, du, du]
                        else:
                            if run:
                                seq.append(f"{KN[run[0]]}x{run[1]}:{run[2]:.1f}(max {run[3]:.1f})")
                                run = None
                            seq.append(f"{_kn(k)}:{du:.1f}@{t_:.0f}")
                    if run:
                        seq.append(f"{KN[run[0]]}x{run[1]}:{run[2]:.1f}(max {run[3]:.1f})")
                    print(f"{tag} {name:4s} itl cta {b} d0 {d0_} done {dn:.1f} | " + " ".join(seq), flush=True)
            if "dt" in tag and name in ("d1", "v1", "d16n", "d32"):
                # deep startup trace (MOE_DT builds): per ring item n < 8, medians over CTAs
                def dmed(k):
                    c = tr[:, k]
                    c = c[(c >= t0) & ((c - t0) < 5000000)]
                    return f"{((c - t0).double() / 1000.0).median():5.2f}" if c.numel() else "   - "
                print(f"{tag} {name:4s} deep: n TMA/loader/data/post/rrecv/rdone " + " | ".join(
                    f"{n}:" + "/".join(dmed(b + n) for b in (60, 68, 76, 84, 92, 100)) for n in range(8)), flush=True)
            if name in ("d1", "v1", "d16n"):
                # item-by-item gaps of the first, median and last CTA to finish (W2 = first phase-1 descriptor)
                order = sorted([(float(dv[b]), b) for b in range(132) if ok[b]])
                for lab_, (_, b) in (("first", order[0]), ("median", order[len(order) // 2]), ("last", order[-1])):
                    ts = [(int(tr[b, 10 + k]) - t0) / 1000 for k in range(100) if tr[b, 10 + k] >= t0]
                    d0 = (int(tr[b, 2]) - t0) / 1000 if tr[b, 2] >= t0 else 0.0
                    w2 = (int(tr[b, 3]) - t0) / 1000 if tr[b, 3] >= t0 else 1e9
                    gs_ = []
                    prev = d0
                    for t_ in ts:
                        gs_.append(("|" if prev <= w2 < t_ else "") + f"{t_ - prev:.1f}")
                        prev = t_
                    print(f"{tag} {name:4s} cta {b} {lab_}: d0 {d0:.1f} items " + " ".join(gs_) + f" | end {(int(tr[b, 7]) - t0) / 1000:.1f}", flush=True)


def _lab_wd(mod, state, flush, tag):
    for name, (bs, counts) in _DIAG_COUNTS.items():
        d = _diag_inputs(bs, counts, "cuda")
        for _ in range(2):
            _lab_call(mod, d, state)
        torch.cuda.synchronize()
        mod.clear_wd()
        flush.sum()
        torch.cuda.synchronize()
        _lab_call(mod, d, state)
        torch.cuda.synchronize()
        g = mod.get_wd().view(132, 8, 8).cpu().double()
        stg = g[:, :, 4]
        ok = stg > 0
        if not ok.any():
            continue
        per = [(g[:, :, i][ok] / stg[ok]).median().item() for i in range(4)]
        un = g[:, :, 5]
        post = (g[:, :, 7][ok] / un[ok]).median().item()
        byw = [((g[:, k, 1] / g[:, k, 4].clamp(min=1))[g[:, k, 4] > 0]).median().item() for k in range(8)]
        g2 = mod.get_wd2().view(132, 8, 4).cpu().double()
        u2 = g2[:, :, 3]
        ok2 = u2 > 0
        pr = [(g2[:, :, i][ok2] / u2[ok2]).median().item() for i in range(3)]
        print(f"{tag} {name:4s} W stage: wait {per[0]:4.0f} comp {per[1]:5.0f} drain {per[2]:4.0f} arrive {per[3]:3.0f} | unit: loop/32 "
              f"{pr[1] / 32:5.0f} epi {pr[2]:5.0f} post {post:5.0f} | units/warp {un[ok].median().item():.0f} | comp by warp "
              + " ".join(f"{v:.0f}" for v in byw), flush=True)


def _lab_bwss(m):
    import statistics
    emit = lambda ln: (print(ln, flush=True), _LAB_KEY.append(ln))
    NB = 64 * 36864  # bytes per SM (64 stages of 36 KB)
    buf = torch.randint(0, 255, (132 * NB + (1 << 20),), dtype=torch.uint8, device="cuda")
    fl = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    tr = torch.zeros(132 * 64, dtype=torch.int64, device="cuda")
    SKIP = 8
    cfgs = [  # (stage, slots, pattern, hint, tsz)
        (36864, 2, 0, 1, 36864), (36864, 3, 0, 1, 36864), (36864, 4, 0, 1, 36864), (36864, 6, 0, 1, 36864),
        (36864, 4, 0, 0, 36864), (36864, 4, 0, 3, 36864), (36864, 2, 1, 1, 36864), (36864, 4, 1, 1, 36864),
        (36864, 4, 2, 1, 36864), (36864, 4, 0, 1, 9216), (73728, 2, 0, 1, 73728), (18432, 8, 0, 1, 18432),
    ]
    for stage, slots, pattern, hint, tsz in cfgs:
        nst = NB // stage
        ss, tot = [], []
        for rep in range(5):
            fl.sum(); torch.cuda.synchronize()
            tr.zero_()
            m.run(buf, nst, stage, slots, pattern, hint, tsz, tr)
            torch.cuda.synchronize()
            t = tr.view(132, 64)[:, :min(nst, 64)].double()
            last = min(nst, 64) - 1
            sk = max(1, min(SKIP * 36864 // stage, last - 4))
            # aggregate steady rate: all SMs' bytes between their stage sk and last, over the common window
            # common window [A, B] where every SM is past its ramp and not yet done: bytes completed inside it
            A, B = t[:, sk].max().item(), t[:, last].min().item()
            if B > A:
                inside = ((t > A) & (t <= B)).sum().item()
                ss.append(inside * stage / ((B - A) * 1e-9) / 1e12)
            tot.append(132 * (last + 1) * stage / ((t[:, last].max() - t[:, 0].min()).item() * 1e-9) / 1e12)
        emit(f"bwss stage {stage // 1024:3d}KB x{slots} pat {pattern} hint {hint} tma {tsz // 1024:2d}KB: steady {statistics.median(ss):.3f} TB/s "
             f"(common window), incl. ramp {statistics.median(tot):.3f}")


def _lab_depth(m):
    # bandwidth vs in-flight bytes per SM, and the latency of a concurrent probe load (L2 hit / DRAM miss)
    import statistics
    per_sm = 1440 * 1024
    buf = torch.randint(0, 255, (132 * per_sm + 4096,), dtype=torch.uint8, device="cuda")
    fl = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    hot = torch.ones(132 * 64 * 8 * 4, dtype=torch.int32, device="cuda")
    cold = torch.ones(132 * 64 * 8 * 4, dtype=torch.int32, device="cuda")
    tr = torch.zeros(132 * 2, dtype=torch.int64, device="cuda")
    lat = torch.zeros(132 * 64 * 2, dtype=torch.int32, device="cuda")
    for stage, slots in [(36864, 6), (73728, 3), (36864, 5), (36864, 4), (73728, 2), (36864, 3), (36864, 2), (18432, 3), (36864, 1)]:
        bws, lh, lc = [], [], []
        for rep in range(5):
            fl.sum(); hot.sum()
            lat.zero_()
            m.run(buf, per_sm, stage, slots, hot, cold, tr, lat, 64, 0)
            torch.cuda.synchronize()
            t = tr.view(132, 2).double()
            bws.append(132 * per_sm / (t[:, 1].max() - t[:, 0].min()).item())
            l = lat.view(132, 64, 2).double()
            h = l[:, :, 0][l[:, :, 0] > 0]; c = l[:, :, 1][l[:, :, 1] > 0]
            if h.numel(): lh.append(h.median().item())
            if c.numel(): lc.append(c.median().item())
        _ln = (f"depth {stage // 1024:3d}KB x {slots} in-flight {stage * slots // 1024:4d}KB/SM: BW {statistics.median(bws) / 1e3:5.3f} TB/s "
               f"probe L2-hit {statistics.median(lh) if lh else 0:6.0f} ns DRAM-miss {statistics.median(lc) if lc else 0:6.0f} ns")
        print(_ln, flush=True)
        _LAB_KEY.append(_ln)


def _lab_cc(state, flush):
    """cold-code cost: call B (experts shifted by 16: cold weights) right after the flush vs right after a call A on
    the unshifted experts (code warm in L2 and the SMs' i-caches, B's weights still cold); base module and each
    timed variant built for the shape"""
    import statistics
    mods = [("base", _module())] + [(t, _LAB_MODS[t]) for t, f in LAB_VARIANTS
                                    if not isinstance(_LAB_MODS.get(t), Exception) and _LAB_MODS.get(t) is not None
                                    and not any(x.startswith("-DMOE_") or x.startswith("SRC:") for x in f)
                                    and t not in ("wloop", "depth", "bwss", "ctl", "clk")]
    _names = _lab_only("cc") or ("d1", "d1x4", "v1", "d16n", "d32n", "Ld32")
    for name, bs, counts, dA in _all_shapes([n for n in _names if n in _DIAG_COUNTS or n in _JL_SEEDS]):
        dB = dict(dA)
        ids = dA["topk_ids"].clone()
        loc = ids < 32
        ids[loc] = (ids[loc] + 16) % 32
        dB["topk_ids"] = ids
        res = []
        for tag, mod in mods:
            _fl = [f for t2, f2 in LAB_VARIANTS if t2 == tag for f in f2]
            if "-DDBG_NOW" in _fl and (bs > 32 if "-DMPASS" in _fl else max(counts) > 8):
                continue
            if any(f.startswith("-DWMAX_NV=") and max(counts) > int(f.split("=")[1]) for t2, f2 in LAB_VARIANTS if t2 == tag for f in f2):
                continue
            for _ in range(2):
                _lab_call(mod, dA, state); _lab_call(mod, dB, state)
            torch.cuda.synchronize()
            gA, gB = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
            with torch.cuda.graph(gA):
                _lab_call(mod, dA, state)
            with torch.cuda.graph(gB):
                _lab_call(mod, dB, state)
            cold, warm = [], []
            for rep in range(24):
                for mode in ((0, 1) if rep % 2 == 0 else (1, 0)):
                    flush.sum()
                    if mode == 1:
                        gA.replay()
                    a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                    a.record(); gB.replay(); b.record()
                    torch.cuda.synchronize()
                    (cold if mode == 0 else warm).append(a.elapsed_time(b) * 1e3)
            c, wm = statistics.median(cold), statistics.median(warm)
            res.append(f"{tag} {c:6.1f}/{wm:6.1f} ({c - wm:4.1f})")
            del gA, gB
        _ln = f"cc {name:4s} cold/warm-code (diff) us: " + " | ".join(res)
        print(_ln, flush=True)
        _LAB_KEY.append(_ln)


CLK_SRC = r"""
#include <torch/extension.h>
#include <stdint.h>
__global__ void __launch_bounds__(384, 1) alu_k(unsigned* out, long long iters) {
  unsigned long long g0, g1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  const long long c0 = clock64();
  unsigned a = threadIdx.x * 0x9E3779B9u, b = blockIdx.x + 1, c = 0x81C081C0u, d = 0x3f803f80u, e = 7;
  for (long long i = 0; i < iters; i++) {
    a = __funnelshift_l(a, b, 10) ^ c;
    b = (a & 0x001B001Bu) * 0x1084u + b;
    unsigned t;
    asm volatile("mul.rn.bf16x2 %0, %1, %2;" : "=r"(t) : "r"(a), "r"(d));
    d ^= t & 0x00FF00FFu;
    c += a ^ b;
    e = (e << 3) ^ (c >> 5) ^ t;
  }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  const long long c1 = clock64();
  out[blockIdx.x * blockDim.x + threadIdx.x] = a ^ b ^ c ^ d ^ e;
  if (threadIdx.x == 0) {
    out[132 * 384 + blockIdx.x * 4] = (unsigned)(c1 - c0); out[132 * 384 + blockIdx.x * 4 + 1] = (unsigned)((c1 - c0) >> 32);
    out[132 * 384 + blockIdx.x * 4 + 2] = (unsigned)(g1 - g0); out[132 * 384 + blockIdx.x * 4 + 3] = (unsigned)((g1 - g0) >> 32);
  }
}
__global__ void __launch_bounds__(384, 1) dram_k(const int4* __restrict__ src, long long n16, int reps, unsigned* out) {
  unsigned long long g0, g1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  const long long c0 = clock64();
  const long long per = n16 / gridDim.x;
  const int4* p = src + per * blockIdx.x;
  int4 acc = make_int4(0, 0, 0, 0);
  for (int r = 0; r < reps; r++) {
    for (long long i = threadIdx.x; i + 7 * 384 < per; i += 8 * 384) {
      int4 v[8];
#pragma unroll
      for (int u = 0; u < 8; u++) v[u] = __ldcs(p + i + u * 384);
#pragma unroll
      for (int u = 0; u < 8; u++) { acc.x ^= v[u].x; acc.y ^= v[u].y; acc.z ^= v[u].z; acc.w ^= v[u].w; }
    }
  }
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  const long long c1 = clock64();
  if (threadIdx.x == 0) {
    out[blockIdx.x * 4] = (unsigned)(c1 - c0); out[blockIdx.x * 4 + 1] = (unsigned)((c1 - c0) >> 32);
    out[blockIdx.x * 4 + 2] = (unsigned)(g1 - g0); out[blockIdx.x * 4 + 3] = (unsigned)((g1 - g0) >> 32);
  }
  if ((acc.x ^ acc.y ^ acc.z ^ acc.w) == 0x12345678) out[132 * 4] = 1;
}
// the kernel's A loop on shared-resident data: MODE 0 decode + HMMA (stage_mma), 1 decode only, 2 HMMA only;
// DRAMCTAS > 0: CTAs below it stream DRAM instead (a chip-wide clock shows on every SM)
__device__ __forceinline__ uint32_t ck_hmul2(uint32_t a, uint32_t b) { uint32_t d; asm("mul.rn.bf16x2 %0, %1, %2;" : "=r"(d) : "r"(a), "r"(b)); return d; }
__device__ __forceinline__ uint32_t ck_scale2(uint32_t word, int byte) { return __byte_perm(word, 0, 0x4440 | byte) * 0x00100010u + 0x70007000u; }
__device__ __forceinline__ uint32_t ck_sel4(const uint4& v, int i) { return i == 0 ? v.x : i == 1 ? v.y : i == 2 ? v.z : v.w; }
__device__ __forceinline__ void ck_mma(float* c, uint32_t a0, uint32_t a1, uint32_t a2, uint32_t a3, uint32_t b0, uint32_t b1) {
  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
      : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]) : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
}
template <int MODE>
__global__ void __launch_bounds__(384, 1) aloop_k(const unsigned char* src, const int4* dsrc, long long dn16, int dctas, int iters,
                                                 unsigned* out) {
  extern __shared__ __align__(16) unsigned char sm[];
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  unsigned long long g0, g1;
  if (blockIdx.x < dctas) {  // DRAM stream CTA
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
    const long long c0 = clock64();
    const long long per = dn16 / dctas;
    const int4* p = dsrc + per * blockIdx.x;
    int4 acc = make_int4(0, 0, 0, 0);
    unsigned long long gn;
    do {
      for (long long i = threadIdx.x; i + 7 * 384 < per; i += 8 * 384) {
        int4 v[8];
#pragma unroll
        for (int u = 0; u < 8; u++) v[u] = __ldcs(p + i + u * 384);
#pragma unroll
        for (int u = 0; u < 8; u++) { acc.x ^= v[u].x; acc.y ^= v[u].y; }
      }
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gn));
    } while (gn - g0 < (unsigned long long)iters * 1000ull);
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
    const long long c1 = clock64();
    if (threadIdx.x == 0) {
      out[blockIdx.x * 4] = (unsigned)(c1 - c0); out[blockIdx.x * 4 + 1] = (unsigned)((c1 - c0) >> 32);
      out[blockIdx.x * 4 + 2] = (unsigned)(g1 - g0); out[blockIdx.x * 4 + 3] = (unsigned)((g1 - g0) >> 32) | ((acc.x ^ acc.y) == 7 ? 0x80000000u : 0);
    }
    return;
  }
  for (int i = threadIdx.x; i < 32 * 1152 / 16; i += blockDim.x) reinterpret_cast<uint4*>(sm)[i] = reinterpret_cast<const uint4*>(src)[i];
  __syncthreads();
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  const long long c0 = clock64();
  float tot = 0.f;
  uint32_t x = 0;
  if (warp < 8) {
    uint4 bq[8][2];
#pragma unroll
    for (int j = 0; j < 8; j++) { bq[j][0] = make_uint4(lane * 0x00010001u, j, 0x3f803f80u, 2); bq[j][1] = make_uint4(j, lane, 3, 0x3f803f80u); }
    unsigned long long gn;
    do {
      for (int u = 0; u < 64; u++) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
        const unsigned char* piece = sm + warp * 4 * 1152;
#pragma unroll
        for (int G = 0; G < 4; G++) {
          const unsigned char* gr = piece + G * 1152;
          uint32_t sw;
          asm volatile("ld.shared.u32 %0, [%1];" : "=r"(sw) : "r"((unsigned)__cvta_generic_to_shared(gr + 1024 + lane * 4)));
#pragma unroll
          for (int jj = 0; jj < 2; jj++) {
            const int j = 2 * G + jj;
            uint4 q4;
            asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(q4.x), "=r"(q4.y), "=r"(q4.z), "=r"(q4.w)
                         : "r"((unsigned)__cvta_generic_to_shared(gr + jj * 512 + lane * 16)));
            const uint32_t Sg = ck_scale2(sw, jj * 2), Sh = ck_scale2(sw, jj * 2 + 1);
#pragma unroll
            for (int s = 0; s < 4; s++) {
              uint32_t a0, a1, a2, a3;
              const uint32_t q = ck_sel4(q4, s);
              if (MODE == 2) { a0 = q; a1 = q ^ Sg; a2 = q ^ Sh; a3 = q; }
              else {
                a0 = ck_hmul2(q & 0x81C081C0u, Sg);
                a1 = ck_hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
                a2 = ck_hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
                a3 = ck_hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
              }
              const uint4& b = bq[j][s >> 1];
              if (MODE == 1) { asm volatile("" :: "r"(a0), "r"(a1), "r"(a2), "r"(a3)); x += a0 + a3; continue; }
              ck_mma((s & 1) ? acc2 : acc, a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
            }
          }
        }
        tot += acc[0] + acc2[1];
      }
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gn));
    } while (gn - g0 < (unsigned long long)iters * 1000ull);
  }
  __syncthreads();
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  const long long c1 = clock64();
  if (threadIdx.x == 0) {
    out[blockIdx.x * 4] = (unsigned)(c1 - c0); out[blockIdx.x * 4 + 1] = (unsigned)((c1 - c0) >> 32);
    out[blockIdx.x * 4 + 2] = (unsigned)(g1 - g0); out[blockIdx.x * 4 + 3] = (unsigned)((g1 - g0) >> 32);
  }
  if (tot == 1.2345f && x == 7) out[132 * 4] = 1;
}
// TMA weight stream like the kernel's A path: 36 KB bulk copies into a 4-slot ring (thread 0 of warp 8), 8 consumer
// warps wait for each slot, optionally run the A loop on it (COMP), and release it; runs for `us` microseconds
__device__ __forceinline__ void ck_mbar_init(uint32_t bar, int count) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" ::"r"(bar), "r"(count)); }
__device__ __forceinline__ void ck_mbar_arrive(uint32_t bar) { asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" ::"r"(bar) : "memory"); }
__device__ __forceinline__ void ck_mbar_expect_tx(uint32_t bar, uint32_t bytes) { asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" ::"r"(bar), "r"(bytes) : "memory"); }
__device__ __forceinline__ void ck_mbar_wait(uint32_t bar, uint32_t parity) {
  asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n" ::"r"(bar), "r"(parity) : "memory"); }
template <int COMP>
__global__ void __launch_bounds__(384, 1) tmas_k(const uint8_t* buf, long long nchunks, int us, unsigned* out) {
  constexpr bool CPA = COMP == 5, LDG = COMP == 6;
  extern __shared__ __align__(128) unsigned char sm[];
  constexpr int ST = 36864, SL = 4;
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm), bars = base + SL * ST;
  volatile int* stop = reinterpret_cast<volatile int*>(sm + SL * ST + 2 * SL * 8);
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  if (threadIdx.x == 0) {
    for (int s = 0; s < SL; s++) { ck_mbar_init(bars + s * 8, CPA ? 32 : 1); ck_mbar_init(bars + (SL + s) * 8, 8); }
    *stop = 0;
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  unsigned long long g0, g1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  const long long c0 = clock64();
  long long done = 0;
  if (warp == 8 && !LDG && (CPA || lane == 0)) {
    for (long long i = 0;; i++) {
      const int s = (int)(i % SL);
      ck_mbar_wait(bars + (SL + s) * 8, (unsigned)(((i / SL) & 1) ^ 1));
      unsigned long long gn;
      asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gn));
      const bool last = gn - g0 > (unsigned long long)us * 1000ull;
      if (last && lane == 0) *stop = 1;
      const uint8_t* src = buf + ((blockIdx.x * 977 + i) % nchunks) * (long long)ST;
      if (CPA) {
        for (int o = lane * 16; o < ST; o += 512)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" ::"r"(base + s * ST + o), "l"(src + o) : "memory");
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" ::"r"(bars + s * 8) : "memory");
      } else {
        ck_mbar_expect_tx(bars + s * 8, ST);
        asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                     ::"r"(base + s * ST), "l"(src), "r"(ST), "r"(bars + s * 8) : "memory");
      }
      if (last) break;
    }
  } else if (warp < 8) {
    uint4 bq[8][2];
#pragma unroll
    for (int j = 0; j < 8; j++) { bq[j][0] = make_uint4(lane * 0x00010001u, j, 0x3f803f80u, 2); bq[j][1] = make_uint4(j, lane, 3, 0x3f803f80u); }
    float tot = 0.f;
    uint4 pq[8];  // LDG mode: this warp's 32 words of the next unit, loaded one unit ahead
    uint32_t psw[4];
    auto ldg_unit = [&](long long i) {
      const uint8_t* src = buf + ((blockIdx.x * 977 + i) % nchunks) * (long long)ST + warp * 4 * 1152;
#pragma unroll
      for (int G = 0; G < 4; G++) {
        psw[G] = __ldcs(reinterpret_cast<const unsigned*>(src + G * 1152 + 1024 + lane * 4));
#pragma unroll
        for (int jj = 0; jj < 2; jj++) pq[2 * G + jj] = __ldcs(reinterpret_cast<const uint4*>(src + G * 1152 + jj * 512 + lane * 16));
      }
    };
    if (LDG) ldg_unit(0);
    for (long long i = 0;; i++) {
      const int s = (int)(i % SL);
      uint4 cq[8];
      uint32_t csw[4];
      if (LDG) {
#pragma unroll
        for (int k = 0; k < 8; k++) cq[k] = pq[k];
#pragma unroll
        for (int k = 0; k < 4; k++) csw[k] = psw[k];
        ldg_unit(i + 1);
      } else {
        ck_mbar_wait(bars + s * 8, (unsigned)((i / SL) & 1));
      }
      if (COMP) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
        uint32_t xs = 0;
        const unsigned char* piece = sm + s * ST + warp * 4 * 1152;
#pragma unroll
        for (int G = 0; G < 4; G++) {
          const unsigned char* gr = piece + G * 1152;
          const uint32_t sw = LDG ? csw[G] : *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
          for (int jj = 0; jj < 2; jj++) {
            const int j = 2 * G + jj;
            const uint4 q4 = LDG ? cq[2 * G + jj] : *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
            if (COMP == 4) { xs ^= q4.x ^ q4.y ^ q4.z ^ q4.w ^ sw; continue; }
            const uint32_t Sg = ck_scale2(sw, jj * 2), Sh = ck_scale2(sw, jj * 2 + 1);
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++) {
              const uint32_t q = ck_sel4(q4, s4);
              uint32_t a0, a1, a2, a3;
              if (COMP == 3) { a0 = q; a1 = q ^ Sg; a2 = q ^ Sh; a3 = q; }
              else {
                a0 = ck_hmul2(q & 0x81C081C0u, Sg);
                a1 = ck_hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
                a2 = ck_hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
                a3 = ck_hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
              }
              if (COMP == 2) { asm volatile("" :: "r"(a0), "r"(a1), "r"(a2), "r"(a3)); xs += a0 + a3; continue; }
              const uint4& b = bq[j][s4 >> 1];
              ck_mma((s4 & 1) ? acc2 : acc, a0, a1, a2, a3, (s4 & 1) ? b.z : b.x, (s4 & 1) ? b.w : b.y);
            }
          }
        }
        tot += acc[0] + acc2[1] + (float)(xs & 1);
      }
      __syncwarp();
      if (!LDG && lane == 0) ck_mbar_arrive(bars + (SL + s) * 8);
      done++;
      if (LDG) {
        unsigned long long gn;
        asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(gn));
        if (gn - g0 > (unsigned long long)us * 1000ull) break;
      } else if (*stop && i >= 8) break;  // (the producer's last request may still land: harmless, the CTA waits below)
    }
    if (tot == 1.2345f) out[132 * 4] = 1;
  }
  __syncthreads();
  // the producer's last copy must land before the CTA exits
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  const long long c1 = clock64();
  if (threadIdx.x == 0) {
    out[blockIdx.x * 4] = (unsigned)(c1 - c0); out[blockIdx.x * 4 + 1] = (unsigned)((c1 - c0) >> 32);
    out[blockIdx.x * 4 + 2] = (unsigned)(g1 - g0); out[blockIdx.x * 4 + 3] = (unsigned)((g1 - g0) >> 32);
    out[132 * 4 + 1 + blockIdx.x] = (unsigned)done;
  }
}
// cluster-remote TMA: 2-CTA clusters, each CTA's producer streams 36 KB units into the PARTNER's ring (remote
// arrive.expect_tx + TMA into the partner's shared memory window); the consumers run the A loop on their own ring
// (filled by the partner) and release slots on the partner's empty barriers. Fixed unit count (no stop flag).
template <int COMP>
__global__ void __cluster_dims__(2, 1, 1) __launch_bounds__(384, 1) tmasx_k(const uint8_t* buf, long long nchunks, long long nunits, unsigned* out) {
  extern __shared__ __align__(128) unsigned char sm[];
  constexpr int ST = 36864, SL = 4;
  const uint32_t base = (uint32_t)__cvta_generic_to_shared(sm), bars = base + SL * ST;
  const int warp = threadIdx.x >> 5, lane = threadIdx.x & 31;
  uint32_t rank;
  asm volatile("mov.u32 %0, %%cluster_ctarank;" : "=r"(rank));
  const uint32_t peer = rank ^ 1u;
  if (threadIdx.x == 0) {
    for (int s = 0; s < SL; s++) { ck_mbar_init(bars + s * 8, 1); ck_mbar_init(bars + (SL + s) * 8, 8); }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  auto remote = [&](uint32_t a) { uint32_t r; asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(r) : "r"(a), "r"(peer)); return r; };
  auto wait_cl = [&](uint32_t bar, unsigned par) {
    asm volatile("{\n.reg .pred p;\nW_%=:\nmbarrier.try_wait.parity.acquire.cluster.shared::cta.b64 p, [%0], %1;\n@!p bra W_%=;\n}\n"
                 ::"r"(bar), "r"(par) : "memory");
  };
  unsigned long long g0, g1;
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g0));
  const long long c0 = clock64();
  long long done = 0;
  if (warp == 8 && lane == 0) {
    for (long long i = 0; i < nunits; i++) {
      const int s = (int)(i % SL);
      wait_cl(bars + (SL + s) * 8, (unsigned)(((i / SL) & 1) ^ 1));  // the peer's consumers released its slot s
      const uint32_t rfull = remote(bars + s * 8), rdst = remote(base + s * ST);
      asm volatile("mbarrier.arrive.expect_tx.release.cluster.shared::cluster.b64 _, [%0], %1;" ::"r"(rfull), "r"(ST) : "memory");
      const uint8_t* src = buf + ((blockIdx.x * 977 + i) % nchunks) * (long long)ST;
      asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
                   ::"r"(rdst), "l"(src), "r"(ST), "r"(rfull) : "memory");
    }
  } else if (warp < 8) {
    uint4 bq[8][2];
#pragma unroll
    for (int j = 0; j < 8; j++) { bq[j][0] = make_uint4(lane * 0x00010001u, j, 0x3f803f80u, 2); bq[j][1] = make_uint4(j, lane, 3, 0x3f803f80u); }
    float tot = 0.f;
    for (long long i = 0; i < nunits; i++) {
      const int s = (int)(i % SL);
      wait_cl(bars + s * 8, (unsigned)((i / SL) & 1));
      if (COMP) {
        float acc[4] = {0.f, 0.f, 0.f, 0.f}, acc2[4] = {0.f, 0.f, 0.f, 0.f};
        const unsigned char* piece = sm + s * ST + warp * 4 * 1152;
#pragma unroll
        for (int G = 0; G < 4; G++) {
          const unsigned char* gr = piece + G * 1152;
          const uint32_t sw = *reinterpret_cast<const uint32_t*>(gr + 1024 + lane * 4);
#pragma unroll
          for (int jj = 0; jj < 2; jj++) {
            const int j = 2 * G + jj;
            const uint4 q4 = *reinterpret_cast<const uint4*>(gr + jj * 512 + lane * 16);
            const uint32_t Sg = ck_scale2(sw, jj * 2), Sh = ck_scale2(sw, jj * 2 + 1);
#pragma unroll
            for (int s4 = 0; s4 < 4; s4++) {
              const uint32_t q = ck_sel4(q4, s4);
              uint32_t a0, a1, a2, a3;
              if (COMP == 3) { a0 = q; a1 = q ^ Sg; a2 = q ^ Sh; a3 = q; }
              else {
                a0 = ck_hmul2(q & 0x81C081C0u, Sg);
                a1 = ck_hmul2(__funnelshift_l(q, q, 10) & 0x81C081C0u, Sh);
                a2 = ck_hmul2(__funnelshift_l(q, q, 13) & 0x81C081C0u, Sg);
                a3 = ck_hmul2(((q & 0x001B001Bu) * 0x1084u) & 0x81C081C0u, Sh);
              }
              const uint4& b = bq[j][s4 >> 1];
              ck_mma((s4 & 1) ? acc2 : acc, a0, a1, a2, a3, (s4 & 1) ? b.z : b.x, (s4 & 1) ? b.w : b.y);
            }
          }
        }
        tot += acc[0] + acc2[1];
      }
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.release.cluster.shared::cluster.b64 _, [%0];" ::"r"(remote(bars + (SL + s) * 8)) : "memory");
      done++;
    }
    if (tot == 1.2345f) out[132 * 4] = 1;
  }
  __syncthreads();
  asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(g1));
  const long long c1 = clock64();
  asm volatile("barrier.cluster.arrive.release.aligned;\nbarrier.cluster.wait.acquire.aligned;" ::: "memory");
  if (threadIdx.x == 0) {
    out[blockIdx.x * 4] = (unsigned)(c1 - c0); out[blockIdx.x * 4 + 1] = (unsigned)((c1 - c0) >> 32);
    out[blockIdx.x * 4 + 2] = (unsigned)(g1 - g0); out[blockIdx.x * 4 + 3] = (unsigned)((g1 - g0) >> 32);
    out[132 * 4 + 1 + blockIdx.x] = (unsigned)done;
  }
}
void tmasx(torch::Tensor buf, int64_t comp, int64_t nunits, torch::Tensor out) {
  const int smem = 4 * 36864 + 2 * 4 * 8 + 16;
  const long long nchunks = buf.numel() / 36864;
#define TMASX_L(C) if (comp == C) { cudaFuncSetAttribute(tmasx_k<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
    tmasx_k<C><<<132, 384, smem>>>((const uint8_t*)buf.data_ptr(), nchunks, nunits, (unsigned*)out.data_ptr()); }
  TMASX_L(0) TMASX_L(1) TMASX_L(3)
}
void tmas(torch::Tensor buf, int64_t comp, int64_t us, torch::Tensor out) {
  const int smem = 4 * 36864 + 2 * 4 * 8 + 16;
  const long long nchunks = buf.numel() / 36864;
#define TMAS_L(C) if (comp == C) { cudaFuncSetAttribute(tmas_k<C>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
    tmas_k<C><<<132, 384, smem>>>((const uint8_t*)buf.data_ptr(), nchunks, (int)us, (unsigned*)out.data_ptr()); }
  TMAS_L(0) TMAS_L(1) TMAS_L(2) TMAS_L(3) TMAS_L(4) TMAS_L(5) TMAS_L(6)
}
void aloop(torch::Tensor src, torch::Tensor dsrc, int64_t mode, int64_t dctas, int64_t us, torch::Tensor out) {
  const int smem = 32 * 1152;
  const unsigned char* s = (const unsigned char*)src.data_ptr(); const int4* d = (const int4*)dsrc.data_ptr();
  const long long dn = dsrc.numel() / 16; unsigned* o = (unsigned*)out.data_ptr();
  if (mode == 0) aloop_k<0><<<132, 384, smem>>>(s, d, dn, (int)dctas, (int)us, o);
  if (mode == 1) aloop_k<1><<<132, 384, smem>>>(s, d, dn, (int)dctas, (int)us, o);
  if (mode == 2) aloop_k<2><<<132, 384, smem>>>(s, d, dn, (int)dctas, (int)us, o);
}
void dram(torch::Tensor src, torch::Tensor out, int64_t reps) {
  dram_k<<<132, 384>>>((const int4*)src.data_ptr(), src.numel() / 16, (int)reps, (unsigned*)out.data_ptr());
}
void alu(torch::Tensor out, int64_t iters) {
  alu_k<<<132, 384>>>((unsigned*)out.data_ptr(), iters);
}
"""
CLK_CPP = "void alu(torch::Tensor out, int64_t iters); void dram(torch::Tensor src, torch::Tensor out, int64_t reps); void aloop(torch::Tensor src, torch::Tensor dsrc, int64_t mode, int64_t dctas, int64_t us, torch::Tensor out); void tmas(torch::Tensor buf, int64_t comp, int64_t us, torch::Tensor out); void tmasx(torch::Tensor buf, int64_t comp, int64_t nunits, torch::Tensor out);"


def _lab_clk(state, flush):
    """SM clock / power / throttle reasons (NVML, sampled every ~2 ms) while (a) the base kernel replays back to back
    with the judge's flush between replays, (b) the same without the flush, (c) an ALU-only kernel, (d) a DRAM stream"""
    import time, statistics
    emit = lambda ln: (print(ln, flush=True), _LAB_KEY.append(ln))
    try:
        import pynvml as nv
    except Exception as ex:
        emit(f"clk: no pynvml ({ex!r})"[:200]); return
    nv.nvmlInit()
    h = nv.nvmlDeviceGetHandleByIndex(torch.cuda.current_device())
    def q(f, *a):
        try:
            return f(h, *a)
        except Exception:
            return -1
    emit(f"clk static: max sm {q(nv.nvmlDeviceGetMaxClockInfo, nv.NVML_CLOCK_SM)} app sm {q(nv.nvmlDeviceGetApplicationsClock, nv.NVML_CLOCK_SM)} "
         f"default app {q(nv.nvmlDeviceGetDefaultApplicationsClock, nv.NVML_CLOCK_SM)} mem {q(nv.nvmlDeviceGetMaxClockInfo, nv.NVML_CLOCK_MEM)} | "
         f"power limit {q(nv.nvmlDeviceGetPowerManagementLimit)} enforced {q(nv.nvmlDeviceGetEnforcedPowerLimit)} | "
         f"temp {q(nv.nvmlDeviceGetTemperature, nv.NVML_TEMPERATURE_GPU)} | idle sm {q(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_SM)} "
         f"power {q(nv.nvmlDeviceGetPowerUsage)}")
    def sample(launch, dur):
        smp = []
        launch()
        t_end = time.time() + dur
        while time.time() < t_end:
            smp.append((q(nv.nvmlDeviceGetClockInfo, nv.NVML_CLOCK_SM), q(nv.nvmlDeviceGetPowerUsage),
                        q(nv.nvmlDeviceGetCurrentClocksThrottleReasons)))
            time.sleep(0.002)
        torch.cuda.synchronize()
        if not smp:
            return "no samples"
        n = len(smp)
        k = smp[n // 4:]  # past the ramp
        clk = statistics.median(x[0] for x in k); pw = statistics.median(x[1] for x in k)
        bits = {}
        for x in k:
            for b in (0x1, 0x2, 0x4, 0x8, 0x20, 0x40, 0x80):
                if x[2] >= 0 and x[2] & b:
                    bits[b] = bits.get(b, 0) + 1
        th = " ".join(f"{b:#x}:{c * 100 // len(k)}%" for b, c in sorted(bits.items()))
        return f"sm {clk:.0f} MHz (min {min(x[0] for x in k)} max {max(x[0] for x in k)}) power {pw / 1000:.0f} W throttle [{th}] n {len(k)}"
    mod = _module()
    for name, bs, counts, d in _all_shapes([n for n in ("J32", "J256") if n in _JL_SEEDS]):
        for _ in range(2):
            _lab_call(mod, d, state)
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _lab_call(mod, d, state)
        reps = 3000 if bs <= 32 else 1500
        def run_flush():
            for _ in range(reps):
                flush.sum(); g.replay()
        def run_noflush():
            for _ in range(reps):
                g.replay()
        emit(f"clk {name} kernel+flush: " + sample(run_flush, 0.25))
        emit(f"clk {name} kernel only : " + sample(run_noflush, 0.25))
        del g
    m = _LAB_MODS.get("clk")
    if m is not None and not isinstance(m, Exception):
        out = torch.zeros(132 * 384 + 132 * 4, dtype=torch.int32, device="cuda")
        r = sample(lambda: m.alu(out, 20000000), 0.25)
        cg = out[132 * 384:].view(132, 4).cpu().long() & 0xFFFFFFFF
        cyc = cg[:, 0] + (cg[:, 1] << 32); ns = cg[:, 2] + (cg[:, 3] << 32)
        emit("clk alu only        : " + r + f" | clock64/globaltimer {(cyc.double() / ns.double()).median().item():.4f} GHz")
        buf = torch.ones(1 << 28, dtype=torch.float32, device="cuda")  # 1 GB
        o2 = torch.zeros(132 * 4 + 4, dtype=torch.int32, device="cuda")
        t0_ = time.time()
        r = sample(lambda: m.dram(buf.view(torch.uint8), o2, 1000), 0.25)
        torch.cuda.synchronize()
        cg = o2[:132 * 4].view(132, 4).cpu().long() & 0xFFFFFFFF
        cyc = cg[:, 0] + (cg[:, 1] << 32); ns = cg[:, 2] + (cg[:, 3] << 32)
        emit("clk dram kernel     : " + r + f" | clock64/globaltimer {(cyc.double() / ns.double()).median().item():.4f} GHz"
             f" | {1000 * (1 << 30) / (ns.double().max().item() * 1e-9) / 1e12:.2f} TB/s")
        asrc = torch.randint(0, 255, (32 * 1152,), dtype=torch.uint8, device="cuda")
        o3 = torch.zeros(132 * 4 + 4, dtype=torch.int32, device="cuda")
        for mode, dct, nm in ((0, 0, "A loop (decode+HMMA)"), (1, 0, "decode only"), (2, 0, "HMMA only"),
                              (0, 44, "A loop + 44 DRAM CTAs"), (1, 44, "decode + 44 DRAM CTAs"), (2, 44, "HMMA + 44 DRAM CTAs")):
            r = sample(lambda: m.aloop(asrc, buf.view(torch.uint8), mode, dct, 150000, o3), 0.12)
            torch.cuda.synchronize()
            cg = o3[:132 * 4].view(132, 4).cpu().long() & 0xFFFFFFFF
            cyc = cg[:, 0] + (cg[:, 1] << 32); ns = cg[:, 2] + ((cg[:, 3] & 0x7FFFFFFF) << 32)
            gz = (cyc.double() / ns.double())
            emit(f"clk {nm:22s}: " + r + f" | in-kernel GHz compute CTAs {gz[dct:].median().item():.4f}"
                 + (f" DRAM CTAs {gz[:dct].median().item():.4f}" if dct else ""))
        o4 = torch.zeros(132 * 4 + 1 + 132, dtype=torch.int32, device="cuda")
        for comp, nm in ((0, "TMA stream only"), (1, "TMA stream + A loop"), (2, "TMA + decode only"), (3, "TMA + HMMA only"),
                         (4, "TMA + LDS only"), (5, "cp.async + A loop"), (6, "direct LDG + A loop")):
            r = sample(lambda: m.tmas(buf.view(torch.uint8), comp, 150000, o4), 0.12)
            torch.cuda.synchronize()
            cg = o4[:132 * 4].view(132, 4).cpu().long() & 0xFFFFFFFF
            cyc = cg[:, 0] + (cg[:, 1] << 32); ns = cg[:, 2] + (cg[:, 3] << 32)
            units = (o4[132 * 4 + 1:].cpu().long() & 0xFFFFFFFF).double()
            bw = (units.sum() * 36864 / (ns.double().max() * 1e-9) / 1e12).item()
            emit(f"clk {nm:22s}: " + r + f" | in-kernel GHz {(cyc.double() / ns.double()).median().item():.4f} | {bw:.2f} TB/s"
                 f" | {(ns.double() / units).median().item():.0f} ns per 36 KB unit")
        for comp, nm in ((0, "XTMA (peer) stream only"), (1, "XTMA (peer) + A loop"), (3, "XTMA (peer) + HMMA only")):
            try:
                r = sample(lambda: m.tmasx(buf.view(torch.uint8), comp, 120000, o4), 0.12)
                torch.cuda.synchronize()
            except Exception as ex:
                emit(f"clk {nm}: failed {ex!r}"[:300]); continue
            cg = o4[:132 * 4].view(132, 4).cpu().long() & 0xFFFFFFFF
            cyc = cg[:, 0] + (cg[:, 1] << 32); ns = cg[:, 2] + (cg[:, 3] << 32)
            units = (o4[132 * 4 + 1:].cpu().long() & 0xFFFFFFFF).double()
            bw = (units.sum() * 36864 / (ns.double().max() * 1e-9) / 1e12).item()
            emit(f"clk {nm:22s}: " + r + f" | in-kernel GHz {(cyc.double() / ns.double()).median().item():.4f} | {bw:.2f} TB/s"
                 f" | {(ns.double() / units).median().item():.0f} ns per 36 KB unit")
        del buf
    # the trace builds (MOE_TRACE) in the judge-like loop: their in-kernel clock64/globaltimer vs NVML meanwhile
    for t, f in LAB_VARIANTS:
        tm = _LAB_MODS.get(t)
        if "-DMOE_TRACE" not in f or tm is None or isinstance(tm, Exception):
            continue
        _only = _lab_only(t)
        for name, bs, counts, d in _all_shapes([n for n in (_only or ()) if n in _DIAG_COUNTS or n in _JL_SEEDS][:1]):
            for _ in range(2):
                _lab_call(tm, d, state)
            torch.cuda.synchronize()
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _lab_call(tm, d, state)
            def run_tr():
                for _ in range(2000 if bs <= 32 else 1000):
                    flush.sum(); g.replay()
            r = sample(run_tr, 0.25)
            tr = tm.get_trace().view(132, 128).cpu().long()
            okc = (tr[:, 124] > 0) & (tr[:, 125] > tr[:, 124]) & (tr[:, 7] > tr[:, 0])
            ghz = ((tr[:, 125] - tr[:, 124]).double() / (tr[:, 7] - tr[:, 0]).double())[okc]
            emit(f"clk {t} {name} trace build + flush: " + r + f" | in-kernel clock64/globaltimer {ghz.median().item():.4f} GHz")
            del g
    big = torch.ones(1 << 28, dtype=torch.float32, device="cuda")  # 1 GB
    def run_dram():
        for _ in range(1200):
            big.sum()
    emit("clk dram stream     : " + sample(run_dram, 0.25))
    torch.cuda.synchronize()
    del big


def _lab(state, ths):
    import time, statistics
    t0 = time.time()
    for th in ths:
        th.join()
    print(f"lab: builds joined after {time.time() - t0:.0f}s: " + ", ".join(f"{k}={'ERR ' + repr(v)[:300] if isinstance(v, Exception) else 'ok'}" for k, v in _LAB_MODS.items()), flush=True)
    flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    _summary = []
    mods = [("base", _module())] + [(t, _LAB_MODS[t]) for t, f in LAB_VARIANTS
                                    if not isinstance(_LAB_MODS.get(t), Exception) and "-DMOE_TRACE" not in f
                                    and "-DMOE_WD" not in f and "-DMOE_AB" not in f and "-DMOE_LB" not in f and t not in ("wloop", "depth", "bwss", "cc", "clk")]
    for name, bs, counts, d in _lab_shapes():
        graphs, ref = {}, None
        for tag, mod in mods:
            _fl = [f for t2, f2 in LAB_VARIANTS if t2 == tag for f in f2]
            if "-DDBG_NOW" in _fl and (bs > 32 if "-DMPASS" in _fl else max(counts) > 8):
                continue  # A-only builds: <= 8 tokens per expert (MPASS: any count, bs <= 32)
            if any(f.startswith("-DWMAX_NV=") and max(counts) > int(f.split("=")[1]) for t2, f2 in LAB_VARIANTS if t2 == tag for f in f2):
                continue  # builds without the larger token variants are valid for bs <= WMAX_NV only
            rr = _lab_rr(tag)
            for _ in range(2):
                o = _lab_call(mod, d, state, rr)
            torch.cuda.synchronize()
            if ref is None:
                ref = o.float()
            err = float((o.float() - ref).norm() / ref.norm().clamp(min=1e-12))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                _lab_call(mod, d, state, rr)
            graphs[tag] = (g, err)
        times = {t: [] for t in graphs}
        tags = list(graphs)
        for rep in range(30):
            for t in (tags if rep % 2 == 0 else tags[::-1]):
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); graphs[t][0].replay(); b.record()
                times[t].append((a, b))
        torch.cuda.synchronize()
        med = {t: statistics.median(a.elapsed_time(b) * 1e3 for a, b in v) for t, v in times.items()}
        _line = f"lab {name:4s}: " + " | ".join(f"{t} {med[t]:7.1f}" + (f" (err {graphs[t][1]:.1e})" if graphs[t][1] > 1e-6 else "") for t in tags)
        _summary.append(_line)
        print(_line, flush=True)
        del graphs
    for t, f in LAB_VARIANTS:
        m = _LAB_MODS.get(t)
        if "-DMOE_TRACE" in f and m is not None and not isinstance(m, Exception):
            _lab_timeline(m, state, flush, t)
        if "-DMOE_WD" in f and m is not None and not isinstance(m, Exception):
            _lab_wd(m, state, flush, t)
        if "-DMOE_AB" in f and m is not None and not isinstance(m, Exception):
            _lab_ab(m, state, flush, t)
        if "-DMOE_LB" in f and m is not None and not isinstance(m, Exception):
            _lab_lb(m, state, flush, t)
        if t == "depth" and m is not None and not isinstance(m, Exception):
            _lab_depth(m)
        if t == "bwss" and m is not None and not isinstance(m, Exception):
            _lab_bwss(m)
        if t == "wloop" and m is not None and not isinstance(m, Exception):
            src = torch.randint(0, 256, (16 * 36864,), dtype=torch.uint8, device="cuda")
            v = src.view(16, 32, 1152)
            v[:, :, 1024:] &= 0x7F
            cyc = torch.zeros(132 * 8 + 200, dtype=torch.int64, device="cuda")
            out = torch.zeros(132 * 256, device="cuda")
            for nv in (16, 32):
                res = []
                for mode in (0, 1, 5, 7):
                    vals = []
                    for rep in range(3):
                        m.run(src, nv, mode, 8, cyc, out, 132)
                        torch.cuda.synchronize()
                        vals.append(cyc[:132 * 8].double().median().item() / 256)
                    res.append(sorted(vals)[1])
                print(f"wloop N{nv}: wgmma full {res[0]:6.0f} | static+drain {res[1]:6.0f} | mma.sync full {res[2]:6.0f} | "
                      f"with support warps {res[3]:6.0f} cycles/stage", flush=True)
    if any(t == "cc" for t, f in LAB_VARIANTS):
        try:
            _lab_cc(state, flush)
        except Exception as ex:  # diagnostics only
            print("cc failed:", repr(ex)[:300], flush=True)
    if any(t == "clk" for t, f in LAB_VARIANTS):
        try:
            _lab_clk(state, flush)
        except Exception as ex:  # diagnostics only
            print("clk failed:", repr(ex)[:300], flush=True)
    # the run's log keeps only its last 16,000 characters: the timing table again, at the end
    for _line in _LAB_KEY:
        print("key " + _line, flush=True)
    for _line in _summary:
        print(_line.replace("lab ", "sum ", 1), flush=True)
