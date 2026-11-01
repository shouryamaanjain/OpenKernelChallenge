# p431: attn8q BAL (template BAL = 1, pt_prefetch bit 44): every CTA takes an equal share of the batch's concatenated
# key tiles (computed in-kernel from all seq_lens, one lane per request), i.e. the tail of request A and possibly the head
# of request B (requires every request >= share + 2 tiles, page 1, one head group; otherwise the static split). Clusters
# of 1. The gatherer maps tile tl >= ntA to B's page-table row; a consumer warpgroup switches to B's query fragments
# (Q8B in the receive region) at its first B tile, red.adds A's partial (x 2^m) into A's accumulator first. At the end
# every warpgroup red.adds its last partial; one arrival per (CTA, request); the request's last CTA finalizes it.
# usage: p431.py SRC DST MODNAME   (SRC = sub_v430b.py)
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
def rep(a, b, cnt=1, region=None):
    global s
    if region is None:
        assert s.count(a) == cnt, (s.count(a), a[:160])
        s = s.replace(a, b)
    else:
        k0, k1 = region
        seg = s[k0:k1]
        assert seg.count(a) == cnt, (seg.count(a), a[:160])
        s = s[:k0] + seg.replace(a, b) + s[k1:]
def region():
    k0 = s.index("__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {")
    k1 = s.index("// ---------------------------------------------------------------- q_len 8, one KV head per CTA", k0)
    return (k0, k1)

rep("template <int CREG, int CC = 0, int E2 = 0, int RC = 0>   // consumer registers after setmaxnreg (gatherers drop to 40); CC: compile-time cluster size; E2: epilogue 2; RC: per-request chunks\n",
    "template <int CREG, int CC = 0, int E2 = 0, int RC = 0, int BAL = 0>   // consumer registers after setmaxnreg (gatherers drop to 40); CC: compile-time cluster size; E2: epilogue 2; RC: per-request chunks; BAL: balanced shares\n")

# --- smem layout: BAL has no gate rows (gates come from global at the finalize); RX holds Q8B + B's query staging
rep("  uint8_t* kvstg = gs + nmine_max * 128;                                  // [NKV][128] bf16\n",
    "  uint8_t* kvstg = gs + (BAL ? 0 : nmine_max * 128);                      // [NKV][128] bf16\n", region=region())
rep("  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [2C][nmine_max][PSTR_H]\n",
    "  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);               // [2C][nmine_max][PSTR_H]; BAL: Q8B [2][64][64] e4m3, qstgB [NQ][128] bf16\n"
    "  uint8_t* Q8B = reinterpret_cast<uint8_t*>(RX);\n"
    "  uint8_t* qstgB = Q8B + 2 * 64 * 64;\n", region=region())

# --- segment computation + b / s overrides
rep("""  const int cid = blockIdx.y;
  const int kc = cid % p.K, rest = cid / p.K, grp = rest % p.ngrp, b = rest / p.ngrp;
""", """  const int cid = blockIdx.y;
  // BAL: equal shares of the batch's concatenated tiles (every warp computes the same; lane = request)
  int bA = 0, a0t = 0, ntA = 0, bB = 0, ntB = 0, narrA = 0, narrB = 0, sA = 0, sB = 0;
  bool bal_on = false;
  if (BAL) {
    const int nb = p.B;
    const int sl_ = lane < nb ? __ldg(p.seq_lens + lane) : 0;
    const int nt_ = lane < nb ? (sl_ + L + TILE - 1) / TILE : 0;
    int inc = nt_;
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) { const int v = __shfl_up_sync(0xffffffffu, inc, d); if (lane >= d) inc += v; }
    const int T = __shfl_sync(0xffffffffu, inc, 31);
    const int share = (T + (int)gridDim.y - 1) / (int)gridDim.y;
    int mn = lane < nb ? nt_ : (1 << 30);
    #pragma unroll
    for (int d = 1; d < 32; d <<= 1) mn = min(mn, __shfl_xor_sync(0xffffffffu, mn, d));
    bal_on = nb <= 32 && p.ngrp == 1 && p.page_shift == 0 && p.window == 0 && mn >= share + 2;
    if (bal_on) {
      const int g0 = cid * share, g1 = min(g0 + share, T);
      bA = __ffs(__ballot_sync(0xffffffffu, lane < nb && inc > g0)) - 1;
      const int incA = __shfl_sync(0xffffffffu, inc, bA), excA = incA - __shfl_sync(0xffffffffu, nt_, bA);
      sA = __shfl_sync(0xffffffffu, sl_, bA);
      a0t = g0 - excA;
      ntA = min(g1, incA) - g0;
      narrA = (incA - 1) / share - excA / share + 1;
      if (g1 > incA) {
        bB = bA + 1;
        ntB = g1 - incA;
        const int incB = __shfl_sync(0xffffffffu, inc, min(bB, 31));
        sB = __shfl_sync(0xffffffffu, sl_, min(bB, 31));
        narrB = (incB - 1) / share - incA / share + 1;
      }
    }
  }
  const int kc = cid % p.K, rest = cid / p.K, grp = rest % p.ngrp, b = (BAL && bal_on) ? bA : rest / p.ngrp;
  __shared__ int s_bal[8];   // BAL: bA, bB, ntA, ntB, narrA, narrB (read where needed: no registers across the loops)
""", region=region())
rep("  const int s = __ldg(p.seq_lens + b);\n",
    "  const int s = (BAL && bal_on) ? sA : __ldg(p.seq_lens + b);\n", region=region())
# B's query rows (staging) with the consumers' prologue loads; no gate rows in BAL
rep("""  if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
""", """  if (BAL && ntB > 0 && tid < 512)
    for (int k = tid; k < NQ * 8; k += 512) {
      const int r = k >> 3, c = k & 7, j = r >> 4, qq = r & 15;
      cp_async16(smem_u32(qstgB + r * 128 + c * 16), p.qkv + ((size_t)bB * L + j) * p.qkv_stride + (grp * 16 + qq) * 64 + c * 8, 16);
    }
  if (tid < L) cp_async8(smem_u32(scl + tid), p.cache_loc + tok0 + tid);
""", region=region())
rep("""  if (tid < 512)
  for (int k = tid; k < nmine * 8; k += 512) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;""", """  if (tid < 512 && !BAL)
  for (int k = tid; k < nmine * 8; k += 512) {
    const int ri = k >> 3, c = k & 7, row = rank + C * ri;""", region=region())
rep("""  const int* ptab = p.page_table + (size_t)b * p.max_pages;
""", """  const int* ptab = p.page_table + (size_t)b * p.max_pages;
""", region=region())
# p0 / chunk for BAL: A's part
rep("  if (RC && p.window == 0) chunk = ((s + L + nparts - 1) / nparts + TILE - 1) / TILE * TILE;   // this request's own keys\n",
    "  if (RC && p.window == 0) chunk = ((s + L + nparts - 1) / nparts + TILE - 1) / TILE * TILE;   // this request's own keys\n"
    "  if (BAL && bal_on) chunk = ntA * TILE;\n", region=region())
rep("""  if (p.window == 0) {
    p0 = q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {""", """  if (p.window == 0) {
    p0 = (BAL && bal_on) ? a0t * TILE : q * chunk;
    ntiles = (chunk + TILE - 1) / TILE;
  } else {""", region=region())
# gatherer helpers: B's tiles
rep("""  auto issue_idx = [&](int tl) {
    if (tl < ntiles && (lane & 7) < 4) {
      const int k = lane & 7, tk = gbase + 16 * k;
      const int pos = p0 + ptile(tl) * TILE + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * QS)) * TILE + 4 * gbase + k), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  auto fast_tile = [&](int tl) {
    const int ptl = ptile(tl), base = p0 + ptl * TILE;
    return p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
  };""", """  auto issue_idx = [&](int tl) {
    if (tl < ntiles && (lane & 7) < 4) {
      const int k = lane & 7, tk = gbase + 16 * k;
      const bool isb = BAL && tl >= ntA;
      const int pos = (isb ? (tl - ntA) * TILE : p0 + ptile(tl) * TILE) + tk;
      const bool ok = pos < maxpos;
      cp_async4(smem_u32(idxr + (tl % (2 * QS)) * TILE + 4 * gbase + k), (isb ? p.page_table + (size_t)bB * p.max_pages : ptab) + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
    }
  };
  auto fast_tile = [&](int tl) {
    if (BAL && tl >= ntA) return true;
    const int ptl = ptile(tl), base = p0 + ptl * TILE;
    return p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0;
  };""", region=region())
rep("""      if (p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16f(kst + so(k), kb_t + off);
          cp_async16f(vst + so(k), vb_t + off);
        }
      } else {""", """      if ((BAL && tl >= ntA) || (p.page_shift == 0 && base + TILE <= min(s, maxpos) && ptl * TILE + TILE <= p1 - p0)) {
        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const uint64_t off = (uint64_t)r[k] * (uint32_t)row_bytes;
          cp_async16f(kst + so(k), kb_t + off);
          cp_async16f(vst + so(k), vb_t + off);
        }
      } else {""", region=region())
# trim: A's part, then B's tiles appended
rep("""  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  const bool has_new = p1 > s;
""", """  if (p.window == 0) {
    p1 = min(p0 + chunk, s + L);
    ntiles = min(ntiles, (max(0, p1 - p0) + TILE - 1) / TILE);
  }
  if (BAL && bal_on) ntiles = ntA + ntB;
  if (BAL && !bal_on) { ntA = ntiles; }   // static split: every tile is "A"
  const bool has_new = p1 > s;
""", region=region())
# new rows into the prologue tiles: only A's tiles
rep("""        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = gbase + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (pos >= s && pos < s + L && pos < p1) {""", """        #pragma unroll
        for (int k = 0; k < 4; k++) {
          const int tk = gbase + 16 * k, pos = p0 + ptile(tl) * TILE + tk;
          if (!(BAL && tl >= ntA) && pos >= s && pos < s + L && pos < p1) {""", region=region())
# lean loop: B's tiles are fast; their entries from B's row
rep("        if (tl < nfast) {\n          const uint32_t kst = ring_u + sl * QSLOT, vst = kst + 2 * KT_BYTES;\n",
    "        if (tl < nfast || (BAL && tl >= ntA)) {\n          const uint32_t kst = ring_u + sl * QSLOT, vst = kst + 2 * KT_BYTES;\n", region=region())
rep("""          if (ik < 4) {
            const int pos = p0 + ptile(tn) * TILE + idx_tk;
            const bool ok = pos < maxpos;
            cp_async4(idx_u + sn * (TILE * 4), ptab + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
          }""", """          if (ik < 4) {
            const bool isb = BAL && tn >= ntA;
            const int pos = (isb ? (tn - ntA) * TILE : p0 + ptile(tn) * TILE) + idx_tk;
            const bool ok = pos < maxpos;
            cp_async4(idx_u + sn * (TILE * 4), (isb ? p.page_table + (size_t)(*(volatile int*)&s_bal[1]) * p.max_pages : ptab) + (ok ? (pos >> p.page_shift) : 0), ok ? 4 : 0);
          }""", region=region())
# B's query rows -> Q8B (appended to the conversion loop: rows NQ + NKV .. NQ + NKV + NQ - 1)
rep("""  #pragma unroll 1
  for (int r0 = 0; r0 < NQ + (has_new ? NKV : 0); r0 += 512 / 8) {
    const int r = r0 + (tid >> 3), u = tid & 7;
    const bool isq = r < NQ, act = r < NQ + (has_new ? NKV : 0);""", """  const int nconv = NQ + ((has_new || (BAL && ntB > 0)) ? NKV : 0) + ((BAL && ntB > 0) ? NQ : 0);
  #pragma unroll 1
  for (int r0 = 0; r0 < nconv; r0 += 512 / 8) {
    const int rb = r0 + (tid >> 3), u = tid & 7;
    const bool isqb = BAL && rb >= NQ + NKV && rb < nconv;   // B's query rows
    const int r = isqb ? rb - NKV - NQ : rb;
    const bool isq = isqb || r < NQ, act = isqb || r < NQ + (has_new ? NKV : 0);""", region=region())
rep("""    const uint4 uv = act ? *reinterpret_cast<const uint4*>((isq ? qstg + r * 128 : kvstg + (r - NQ) * 128) + u * 16)
                         : make_uint4(0, 0, 0, 0);""", """    const uint4 uv = act ? *reinterpret_cast<const uint4*>((isqb ? qstgB + r * 128 : isq ? qstg + r * 128 : kvstg + (r - NQ) * 128) + u * 16)
                         : make_uint4(0, 0, 0, 0);""", region=region())
rep("""    if (isq) {
      *reinterpret_cast<uint2*>(Q8 + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8) = w2;""", """    if (isq) {
      *reinterpret_cast<uint2*>((isqb ? Q8B : Q8) + (hh * 64 + j * 8 + i) * 64 + (((u >> 1) ^ ((i >> 1) & 3)) << 4) + (u & 1) * 8) = w2;""", region=region())
open(dst, "w").write(s)
print("stage 1 ok")

# ---------------- stage 2: consumers (query switch, flushes) and the BAL epilogue
s = open(dst).read()
rep("""    uint32_t qf[2][4];
    {
      const uint8_t* qh = Q8 + h * KT_BYTES;
      const int r0 = 16 * cwp + g, r1 = r0 + 8;
      #pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        const int c0 = 2 * ks, c1 = 2 * ks + 1;
        qf[ks][0] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c0 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
        qf[ks][1] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c0 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
        qf[ks][2] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c1 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
        qf[ks][3] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c1 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
      }
    }
""", """    uint32_t qf[2][4];
    auto load_qf = [&](const uint8_t* qbase) {
      const uint8_t* qh = qbase + h * KT_BYTES;
      const int r0 = 16 * cwp + g, r1 = r0 + 8;
      #pragma unroll
      for (int ks = 0; ks < 2; ks++) {
        const int c0 = 2 * ks, c1 = 2 * ks + 1;
        qf[ks][0] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c0 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
        qf[ks][1] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c0 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
        qf[ks][2] = *reinterpret_cast<const uint32_t*>(qh + r0 * 64 + ((c1 ^ ((r0 >> 1) & 3)) << 4) + 4 * t);
        qf[ks][3] = *reinterpret_cast<const uint32_t*>(qh + r1 * 64 + ((c1 ^ ((r1 >> 1) & 3)) << 4) + 4 * t);
      }
    };
    const int it_sw = BAL ? ntA + ((ntA - par) & 1) : (1 << 30);   // this warpgroup's first tile of request B
    load_qf((BAL && par >= it_sw) ? Q8B : Q8);
    // BAL: this warpgroup's (unnormalized) rows x 2^m into request req's accumulators (one head group)
    auto flush_rows = [&](int req) {
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        const float lt = o[32 + 2 * hf];
        const float sc = lt > 0.f ? ex2(R[hf] * 0.125f) : 0.f;
        const int row = (2 * cwp + hf) * 16 + h * 8 + g;
        float* ga = p.gpart + ((size_t)req * ROWS + row) * PSTR;
        #pragma unroll
        for (int mm = 0; mm < 4; mm++)
          red_add_v4(ga + 16 * mm + 4 * t, o[8 * mm + 2 * hf] * sc, o[8 * mm + 4 + 2 * hf] * sc, o[8 * mm + 1 + 2 * hf] * sc, o[8 * mm + 5 + 2 * hf] * sc);
        if (t == 0) red_add_f32(ga + 64, lt * sc);
      }
    };
""", region=region())
rep("      if (p.window ? ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) : it >= it_mask) {   // masked keys -> f16 -inf\n",
    "      if (p.window ? ((pos0 + TILE > safe_hi) || (pos0 < safe_lo)) : (it < it_sw && it >= it_mask)) {   // masked keys -> f16 -inf\n", region=region())
rep("""      wgmma_n72(o, pr[0], dvt);
      wgmma_n72(o, pr[1], dvt + 2);
      issue_qk(sl2);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
      sl = sl2;
    }
    // ---- 4c. push partial rows: row (token 2*cwp + hf, head 8*h + g); 2 partials per row per CTA (one per parity).
    // Thread t holds dims 16mm + 4t..+3 of row g as o[8mm], o[8mm+4], o[8mm+1], o[8mm+5] (row g+8: +2).
    cluster_wait();
    const uint32_t rx_base = smem_u32(RX);
""", """      wgmma_n72(o, pr[0], dvt);
      wgmma_n72(o, pr[1], dvt + 2);
      const bool sw = BAL && it + 2 == it_sw && it_sw < ntiles;   // the next own tile is request B's
      if (sw) load_qf(Q8B);
      issue_qk(sl2);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
      if (sw) {   // A's partial is complete: into A's accumulators; restart for B
        flush_rows(*(volatile int*)&s_bal[0]);
        #pragma unroll
        for (int i = 0; i < 36; i++) o[i] = 0.f;
        R[0] = -320.f; R[1] = -320.f;
        fence_f(o);
      }
      sl = sl2;
    }
    // ---- 4c. push partial rows: row (token 2*cwp + hf, head 8*h + g); 2 partials per row per CTA (one per parity).
    // Thread t holds dims 16mm + 4t..+3 of row g as o[8mm], o[8mm+4], o[8mm+1], o[8mm+5] (row g+8: +2).
    cluster_wait();
    if (BAL) {   // the warpgroup's last segment: B's if it took any B tile
      const int last = par < ntiles ? par + 2 * ((ntiles - 1 - par) / 2) : -1;
      if (last >= 0) flush_rows(last >= it_sw ? *(volatile int*)&s_bal[1] : *(volatile int*)&s_bal[0]);
    } else {
    const uint32_t rx_base = smem_u32(RX);
""", region=region())
rep("""      if (t == 0) st_async_v2(dml, R[hf] * 0.125f, lt, bar);
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\\n" ::: "memory");
  }
  if (is_gather) cluster_wait();
""", """      if (t == 0) st_async_v2(dml, R[hf] * 0.125f, lt, bar);
    }
    }
    asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\\n" ::: "memory");
  }
  if (is_gather) cluster_wait();
  if (BAL) {   // one arrival per (CTA, request) after all of the CTA's red.adds; the request's last CTA finalizes it
    __syncthreads();
    const int eA = s_bal[0], eB = s_bal[1], entB = s_bal[3];
    if (tid == 0) {
      int f = arrive_last(p.counter + eA, s_bal[4]) ? 1 : 0;
      if (entB > 0 && arrive_last(p.counter + eB, s_bal[5])) f |= 2;
      s_flag[0] = f;
    }
    __syncthreads();
    const int fl = s_flag[0];
    #pragma unroll 1
    for (int pass = 0; pass < 2; pass++) {
      if (!(fl & (1 << pass))) continue;
      const int rq = pass ? eB : eA;
      #pragma unroll 1
      for (int r0 = 0; r0 < ROWS; r0 += NTQ / 8) {
        const int row = r0 + (tid >> 3), d8 = tid & 7;
        const bool act = row < ROWS;
        const int rw = act ? row : 0;
        const int j = rw >> 4, qh = rw & 15;
        float* ga = p.gpart + ((size_t)rq * ROWS + rw) * PSTR;
        float o[8], lt = 0.f;
        uint4 gv = make_uint4(0, 0, 0, 0);
        if (act) {
          gv = __ldg(reinterpret_cast<const uint4*>(p.qkv + ((size_t)rq * L + j) * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + qh * 64 + d8 * 8));
          const float4 a0 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8)), a1 = __ldcg(reinterpret_cast<const float4*>(ga + 8 * d8 + 4));
          lt = __ldcg(ga + 64);
          o[0] = a0.x; o[1] = a0.y; o[2] = a0.z; o[3] = a0.w; o[4] = a1.x; o[5] = a1.y; o[6] = a1.z; o[7] = a1.w;
          reinterpret_cast<float4*>(ga + 8 * d8)[0] = make_float4(0.f, 0.f, 0.f, 0.f);
          reinterpret_cast<float4*>(ga + 8 * d8)[1] = make_float4(0.f, 0.f, 0.f, 0.f);
          if (d8 == 0) ga[64] = 0.f;
        } else {
          #pragma unroll
          for (int e = 0; e < 8; e++) o[e] = 0.f;
        }
        finalize_row8(p, lt, o, vs, gv, (size_t)rq * L + j, qh, d8, act);
      }
    }
    return;
  }
""", region=region())
# static fallback inside the BAL instance: one request per CTA, narrA = CTAs per request
rep("  if (BAL && !bal_on) { ntA = ntiles; }   // static split: every tile is \"A\"\n",
    "  if (BAL && !bal_on) { ntA = ntiles; bA = b; ntB = 0; narrA = nparts; }   // static split: every tile is \"A\"\n"
    "  if (BAL && tid == 0) { s_bal[0] = bA; s_bal[1] = bB; s_bal[2] = ntA; s_bal[3] = ntB; s_bal[4] = narrA; s_bal[5] = narrB; }\n", region=region())

# ---------------- host: BAL launch (clusters of 1, grid (1, B K C), p.K = K C); smem without gate rows, RX = Q8B + staging
rep("""      auto kq = rc ? (e2 == 1 ? attn8q_kernel<104, 0, 1, 1> : e2 == 2 ? attn8q_kernel<104, 0, 2, 1> : attn8q_kernel<104, 0, 0, 1>)
                   : (e2 == 1 ? attn8q_kernel<104, 0, 1> : e2 == 2 ? attn8q_kernel<104, 0, 2> : ((pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>));   // (a compile-time C = 2 instance runs slower)
""", """      auto kq = rc ? (e2 == 1 ? attn8q_kernel<104, 0, 1, 1> : e2 == 2 ? attn8q_kernel<104, 0, 2, 1> : attn8q_kernel<104, 0, 0, 1>)
                   : (e2 == 1 ? attn8q_kernel<104, 0, 1> : e2 == 2 ? attn8q_kernel<104, 0, 2> : ((pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>));   // (a compile-time C = 2 instance runs slower)
      if (((pt_prefetch >> 44) & 1) && page_shift == 0 && p.ngrp == 1 && B <= 32) {   // BAL: balanced shares, clusters of 1
        kq = attn8q_kernel<104, 1, 0, 0, 1>;
        cfg.gridDim = dim3(1, C * K * p.ngrp * B, 1);
        at[0].val.clusterDim.x = 1;
        p.K = (int)(K * C);
        cfg.dynamicSmemBytes = QS * QSLOT + 4 * VT_BYTES + 2 * QS * TILE * 4 + QPL * 2 * 64 * 64 + 8 * 64 * 4 + 8 * 256 + (2 * QS + 2) * 8 + 64 + 128
                               + 32 * 128 + 2 * 64 * 64 + NQB * 128;
      }
""")
rep("constexpr int NTQ = 640;", "constexpr int NQB = 128;   // BAL: B's query staging rows\nconstexpr int NTQ = 640;")
rep("      cudaFuncSetAttribute(kq, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smemq);\n",
    "      cudaFuncSetAttribute(kq, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)cfg.dynamicSmemBytes);\n")
rep("Q_RC = False             # attn8q full attention: per-request chunks from the actual length (not max_pages)\n",
    "Q_RC = False             # attn8q full attention: per-request chunks from the actual length (not max_pages)\n"
    "Q_BAL = True             # attn8q full attention: balanced shares of the batch's concatenated tiles (clusters of 1)\n")
rep("((1 << 42) if Q_RC else 0)", "((1 << 42) if Q_RC else 0) | ((1 << 44) if Q_BAL else 0)")
open(dst, "w").write(s)
print("wrote", dst)
