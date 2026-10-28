"""v252 = v251 + moe8 PRE-WARM path (knob _M8PW, grid bit 44 -> p.prew2) + moeprep early release (knob _MPETRIG,
moeprep clear bit 1), fork B.
Why (H200 m8ab probe, sub_m8ab251): an instruction fetch queues behind the SM's in-flight TMA bytes, so code that first
runs inside moe8's start-up burst is slow (the dry W2 pass took 3.4 us when it mostly ran before the first TMA, 5.6 us
inside the burst; ETMA lost because the producer's and the W13 paths then ran cold inside it). The pre-warm path (T <= 8,
not fused / hybrid, no dynamic tail) runs one DRY iteration of every role's own loop (the same code: no barrier traffic,
TMAs, global loads / stores, reductions or remote writes) BEFORE the PDL wait, while the SM has nothing in flight:
consumers a W13 stage + the W2 halves + both token-row load sites (predicated off), the producer an issue (its first
empty-slot wait returns at once), the reducer a SwiGLU pass. The reducer warp builds the unit tables (warp 0 is busy
with its dry pass) and releases them on a new mbarrier (TABB); the consumers' first token-row loads are signalled on
another (BLDB, count NCW) instead of named barrier 6. The old path is unchanged (other T / modes, knob off).
moeprep early release: moeprep triggers its dependents at entry instead of after its wait, so moe8's CTAs start as soon
as the pooler's CTA on their SM exits (a longer pre-wait window). moe8 reads nothing from its predecessors before its
PDL wait. Only on the moeprep -> moe8 edge (T <= 8 with moe8). usage: python build_v252.py src.py out.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (old[:90], n)
    s = s.replace(old, new)


# ---- Params / host
rep("  int idf;    // grid bit 43: with etma, warp 0's id loads before the early token rows (v251)\n};",
    "  int idf;    // grid bit 43: with etma, warp 0's id loads before the early token rows (v251)\n"
    "  int prew2;  // grid bit 44: T <= 8 pre-warm path (v252)\n};")
rep("  p.idf = (int)((grid >> 43) & 0x1);      // grid bit 43: ids before the early rows (v251)\n",
    "  p.idf = (int)((grid >> 43) & 0x1);      // grid bit 43: ids before the early rows (v251)\n"
    "  p.prew2 = (int)((grid >> 44) & 0x1);    // grid bit 44: pre-warm path (v252)\n")
# ---- two more mbarriers: TABB (tables ready, count 1) and BLDB (first token rows issued, count NCW)
rep("constexpr int NBARS = 2 * NSLOT + 3 * NXB + NPK * (NPKB + 1);",
    "constexpr int NBARS = 2 * NSLOT + 3 * NXB + NPK * (NPKB + 1) + 2;   // + TABB, BLDB (v252 pre-warm path)")
rep("constexpr int XCH = 2 * NSLOT, FRE = XCH + NXB, PKB = FRE + NXB, PKF = PKB + NPK * NPKB, IFR = PKF + NPK;   // barrier indices",
    "constexpr int XCH = 2 * NSLOT, FRE = XCH + NXB, PKB = FRE + NXB, PKF = PKB + NPK * NPKB, IFR = PKF + NPK;   // barrier indices\n"
    "constexpr int TABB = IFR + NXB, BLDB = TABB + 1;   // v252: tables ready (reducer) / first token rows issued (consumers)")
rep("""    for (int i = 0; i < NPK; i++) mbar_init(bars_s + (PKF + i) * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");""",
    """    for (int i = 0; i < NPK; i++) mbar_init(bars_s + (PKF + i) * 8, 1);
    mbar_init(bars_s + TABB * 8, 1); mbar_init(bars_s + BLDB * 8, NCW);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");""")

# the unit list's UL_PEND init: by the warp that builds the tables (the reducer in the pre-warm path; program order)
rep("""  if (warp == 0)
    for (int i = lane; i < MAXU; i += 32) S.ul[i] = UL_PEND;""",
    """  const bool pw = p.prew2 && p.T <= MAXT && p.pp == nullptr && p.amax == 0 && p.dynpct == 0;   // v252 pre-warm path
  if (warp == (pw ? W_RED : 0))   // the table warp (program order: the init precedes its table writes)
    for (int i = lane; i < MAXU; i += 32) S.ul[i] = UL_PEND;""")
# ---- the pre-warm path, right after the prologue (before the default path's PDL wait)
PW = r"""#if !defined(M8_BULKRED) && !defined(M8_NORED) && !defined(M8_NOLOAD) && !defined(M8_PROG) && !defined(M8_HOIST) && \
    !defined(M8_NOPF) && !defined(M8_NT1)
  // ---- v252 pre-warm path (p.prew2): T <= 8, not fused / hybrid, no dynamic tail. Every role runs one DRY iteration of
  // its own loop before the PDL wait (the same code as its real iterations; nothing that touches barriers, TMA, global
  // memory or the partner), while this SM has no TMA bytes in flight, so the cold code is fetched before the start-up
  // burst instead of behind it. The reducer warp builds the tables (TABB), the consumers signal their first token-row
  // loads on BLDB (the producer's first TMA waits for both).
  if (pw) {
    constexpr int DRYU = 0;   // the dry pass's unit code (expert 0, quad 0): addresses only
    auto getu = [&](int k) -> int {
      if (k >= MAXU) return UL_END;
      int v = *reinterpret_cast<volatile int*>(&S.ul[k]);
      while (v == UL_PEND) { __nanosleep(32); v = *reinterpret_cast<volatile int*>(&S.ul[k]); }
      return v;
    };
    // barrier inits visible cluster-wide before any remote access: every thread arrives once, early
    asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");
    if (warp == W_RED) {
      const int g = lane >> 2, c = lane & 3;
      const float g1r = __ldg(p.gs1 + lane), g2r = __ldg(p.gs2 + lane);
      asm volatile("griddepcontrol.wait;" ::: "memory");   // the routing ids from moeprep
      if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
      {   // the T <= 8 tables (the default path's warp-0 code)
        const int npairs = p.T * TOPK;
        int v0 = lane < npairs ? __ldg(p.ids + lane) - ls : -1;
        int v1 = lane + 32 < npairs ? __ldg(p.ids + lane + 32) - ls : -1;
        v0 = (v0 >= 0 && v0 < NEXP) ? v0 : -1;
        v1 = (v1 >= 0 && v1 < NEXP) ? v1 : -1;
        const unsigned lt = (1u << lane) - 1;
        S.ntok[lane] = 0;
        __syncwarp();
        const unsigned m0 = __match_any_sync(FULL, v0), m1 = __match_any_sync(FULL, v1);
        const int r0 = __popc(m0 & lt), r1 = __popc(m1 & lt);
        if (v0 >= 0) {
          S.tok[v0][r0] = (unsigned char)(lane / TOPK); S.route[v0][r0] = (unsigned short)lane;
          if (r0 == 0) S.ntok[v0] = __popc(m0);
        }
        __syncwarp();
        const int b1 = v1 >= 0 ? S.ntok[v1] : 0;
        __syncwarp();
        if (v1 >= 0) {
          S.tok[v1][b1 + r1] = (unsigned char)((lane + 32) / TOPK); S.route[v1][b1 + r1] = (unsigned short)(lane + 32);
          if (r1 == 0) S.ntok[v1] = b1 + __popc(m1);
        }
        __syncwarp();
        const int cnt = S.ntok[lane];
        const unsigned act = __ballot_sync(FULL, cnt > 0);
        if (cnt > 0) S.ex[__popc(act & lt)] = lane;
        S.gs1[lane] = g1r;
        S.gs2[lane] = g2r;
        __syncwarp();
        const int E_ = __popc(act), U_ = 64 * E_;
        const int u0 = (int)((long)cl * U_ / ncl), u1 = (int)((long)(cl + 1) * U_ / ncl);
        for (int u = u0 + lane; u < u1; u += 32) S.ul[u - u0] = S.ex[u >> 6] | ((u & 63) << 8) | (1 << 24);
        S.unch[lane] = cnt > 0 ? 1 : 0;
        S.ubase[lane] = 64 * __popc(act & lt);
        if (lane == 0) {
          S.E = E_; S.U = U_; S.ns = u1 - u0;
          if (u1 - u0 < MAXU) S.ul[u1 - u0] = UL_END;
        }
      }
#ifdef M8_TRACE
      if (lane == 0) g_m8tr[blockIdx.x * 64 + 2] = gtime();
#endif
      __syncwarp();
      if (lane == 0) mbar_arrive_rel(bars_s + TABB * 8);   // tables visible to the other roles
      for (int k = -1;; k++) {
        if (k == 0) asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
        const bool dry = k < 0;
        const int ui = dry ? DRYU : getu(k);
        if (ui == UL_END) break;
        const int e = ui & 255, j = dry ? 0 : k % NXB, b = dry ? 0 : k % NPK;
        const float4* pk = part + b * (4 * NCW * 32);
        float4 s4[4];
        if (!dry) mbar_wait(bars_s + (PKB + b) * 8, (k / NPK) & 1);
#pragma unroll
        for (int i = 0; i < 4; i++) s4[i] = pk[(i * NCW) * 32 + lane];
#pragma unroll
        for (int w = 1; w < NCW; w++)
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const float4 v = pk[(i * NCW + w) * 32 + lane];
            s4[i].x += v.x; s4[i].y += v.y; s4[i].z += v.z; s4[i].w += v.w;
          }
        const float gsc = S.gs1[e];
        uint32_t wa[4], wb[4];
#pragma unroll
        for (int i = 0; i < 4; i++) {
          const float ga = s4[i].x * gsc, gb = s4[i].y * gsc, ua = s4[i].z * gsc, ub = s4[i].w * gsc;
          const float va = __fdividef(ga, 1.f + __expf(-ga)) * ua, vb = __fdividef(gb, 1.f + __expf(-gb)) * ub;
          const float na = __shfl_down_sync(FULL, va, 4), nb = __shfl_down_sync(FULL, vb, 4);
          wa[i] = bf2(va, na); wb[i] = bf2(vb, nb);
        }
        if (k >= NXB) {   // buffer j: our consumers are done with unit k - 3: tell the partner, wait for its consumers
          mbar_wait(bars_s + (IFR + j) * 8, ((k / NXB) - 1) & 1);
          if (lane == 0) mbar_arrive_remote(map_rank(bars_s + (FRE + j) * 8, other));
          mbar_wait_cl(bars_s + (FRE + j) * 8, ((k / NXB) - 1) & 1);
        }
        if ((g & 1) == 0 && !dry) {
          __nv_bfloat16* ib = inter + j * (MAXT * 64);
          const uint32_t rbar = map_rank(bars_s + (XCH + j) * 8, other);
#pragma unroll
          for (int i = 0; i < 4; i++) {
            const int f = 8 * (4 * (int)rank + i) + g;
            uint32_t* la = reinterpret_cast<uint32_t*>(ib + (2 * c) * 64 + f);
            uint32_t* lb = reinterpret_cast<uint32_t*>(ib + (2 * c + 1) * 64 + f);
            *la = wa[i];
            *lb = wb[i];
            st_async_b32(map_rank(smem_u32(la), other), wa[i], rbar);
            st_async_b32(map_rank(smem_u32(lb), other), wb[i], rbar);
          }
        }
        __syncwarp();
        if (lane == 0 && !dry) { mbar_arrive(bars_s + (PKF + b) * 8); mbar_expect_tx(bars_s + (XCH + j) * 8, MAXT * 32 * 2); }
      }
    } else if (warp == W_PROD) {
      if (lane == 0) {   // stage order: W13 (k), then W2 (k - 1)
        const uint64_t pol_first = l2_evict_first(), pol_keep = l2_evict_normal();
        uint64_t pol = pol_first;
        int n = 0;
        auto issue = [&](const uint8_t* src, bool dry) {
          const int slot = n % NSLOT;
          if (!dry && p.cap > 0 && n >= p.cap) {
            const int m = n - p.cap;
            mbar_wait(bars_s + (m % NSLOT) * 8, (m / NSLOT) & 1);
          }
          mbar_wait(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);   // dry: n = 0 on a fresh barrier, returns at once
          if (!dry) {
            mbar_expect_tx(bars_s + slot * 8, STAGE);
            tma_load_ef(ring_s + slot * STAGE, src, STAGE, bars_s + slot * 8, pol);
            if (n == 0) M8T(49);
          }
          n++;
        };
        for (int k = -1;; k++) {
          const bool dry = k < 0;
          if (k == 0) {
            n = 0;
            mbar_wait(bars_s + TABB * 8, 0);   // tables
            mbar_wait(bars_s + BLDB * 8, 0);   // every consumer's first token-row loads are out (they precede any TMA)
            M8T(54);
          }
          const int ui = dry ? DRYU : getu(k);
          if (ui != UL_END) {
            const int e = ui & 255, q = (ui >> 8) & 255;
            pol = (ui >> 24) ? pol_first : pol_keep;
            const uint8_t* b13 = p.w1 + L2W(((size_t)e * 512 + 8 * q + 4 * rank) * STAGE);
            for (int i = 0; i < 4; i++) {
              issue(b13 + (size_t)i * STAGE, dry);
              if (dry) break;
            }
          }
          if (k >= 1) {
            const int up = getu(k - 1), e = up & 255, q = (up >> 8) & 255;
            pol = (up >> 24) ? pol_first : pol_keep;
            const uint8_t* b2 = p.w2q + L2W((((size_t)e * 64 + q) * 256 + 128 * rank) * QB);
            for (int h = 0; h < 2; h++) issue(b2 + (size_t)h * 64 * QB, false);
          }
          if (ui == UL_END) break;
        }
      }
      __syncwarp();
      asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
    } else {   // consumers
      const int g = lane >> 2, c = lane & 3;
      int n = 0;
      uint4 bq[JPW][2];
      // B of the W13 m-tiles for unit ui (this warp's K piece of its token rows, token column g); dry: predicated off
      auto load_bq = [&](int ui, bool dry) {
        const int e = ui & 255, ch = (ui >> 16) & 255, idx = MAXT * ch + g;
        const bool valid = !dry && idx < S.ntok[e];
        const __nv_bfloat16* src = p.x + (size_t)(valid ? S.tok[e][idx] : 0) * HD + warp * KPW + 16 * c;
#pragma unroll
        for (int jj = 0; jj < JPW; jj++)
#pragma unroll
          for (int hh = 0; hh < 2; hh++)
            asm volatile("{\n.reg .pred pv;\nsetp.ne.u32 pv, %5, 0;\nmov.b32 %0, 0;\nmov.b32 %1, 0;\nmov.b32 %2, 0;\nmov.b32 %3, 0;\n"
                         "@pv ld.global.nc.v4.u32 {%0, %1, %2, %3}, [%4];\n}"
                         : "=&r"(bq[jj][hh].x), "=&r"(bq[jj][hh].y), "=&r"(bq[jj][hh].z), "=&r"(bq[jj][hh].w)
                         : "l"(src + jj * 64 + 8 * hh), "r"((unsigned)valid));
      };
      auto ztargets = [&](int u2, float* (&zt)[MAXT / 2]) -> int {   // W2 reduction targets of unit u2; returns its tokens
        const int e2 = u2 & 255, ch2 = (u2 >> 16) & 255, nt2 = min(MAXT, S.ntok[e2] - MAXT * ch2);
#pragma unroll
        for (int i = 0; i < MAXT / 2; i++) {
          const int t = (lane + 32 * i) >> 4;
          zt[i] = p.z + (size_t)S.route[e2][MAXT * ch2 + (t < nt2 ? t : 0)] * HD + 4 * ((lane + 32 * i) & 15);
        }
        return nt2;
      };
      for (int k = -1;; k++) {
        const bool dry = k < 0;
        if (k <= 0) {   // the first token rows (one call site for the dry and the real iteration)
          if (k == 0) {
            asm volatile("griddepcontrol.wait;" ::: "memory");   // token rows from moeprep
            mbar_wait(bars_s + TABB * 8, 0);
            n = 0;
          }
          const int uf = dry ? DRYU : getu(0);   // UL_END: this cluster has no units (e.g. 64 units of one expert over 66)
          load_bq(uf == UL_END ? DRYU : uf, dry || uf == UL_END);
          if (k == 0) {
            __syncwarp();
            if (lane == 0) mbar_arrive(bars_s + BLDB * 8);   // our first loads are issued: the producer may start
            M8T(51);
            asm volatile("barrier.cluster.wait.acquire.aligned;" ::: "memory");
            M8T(52);
          }
        }
        const int ui = dry ? DRYU : getu(k);
        const bool has = dry || ui != UL_END;
        // dry pass split over the warps so the two big code paths are fetched in parallel: warps NCW/2.. take a W13 stage,
        // warps ..NCW/2 the W2 halves (the SM's instruction cache then holds both for every warp)
        const bool d13 = !dry || warp >= NCW / 2, d2 = !dry || warp < NCW / 2;
        float* zt[MAXT / 2];
        if (has && d13) {   // ---- W13 of unit k (dry: one stage, nothing stored)
          const int kb = dry ? 0 : k % NPK;
          float4* pk = part + kb * (4 * NCW * 32);
          const int n_save = n;
#pragma unroll 1
          for (int i = 0; i < 4; i++, n++) {
            const int slot = n % NSLOT;
            if (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
            if (k == 0 && i == 0) M8T(48);
            float acc[4] = {0.f, 0.f, 0.f, 0.f};
            stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
            if (dry) break;
            if (i == 0 && k >= NPK) mbar_wait(bars_s + (PKF + kb) * 8, ((k / NPK) - 1) & 1);
            pk[(i * NCW + warp) * 32 + lane] = make_float4(acc[0], acc[1], acc[2], acc[3]);
            __syncwarp();
            if (lane == 0) mbar_arrive(bars_s + (NSLOT + slot) * 8);
          }
          if (dry) n = n_save;
          if (!dry) {
            __syncwarp();
            if (lane == 0) mbar_arrive_rel(bars_s + (PKB + kb) * 8);
            M8T(3 + 2 * k);
          }
          {   // the next unit's token rows if its (expert, chunk) differs (dry: the same call site, predicated off)
            const int un = dry ? DRYU : getu(k + 1);
            if (dry || (un != UL_END && p.T > 1 && (un & 0xFF00FF) != (ui & 0xFF00FF))) load_bq(un, dry);
          }
        }
        if (k >= 1 || (dry && d2)) {   // ---- W2 of unit k - 1 (dry: unit DRYU's targets, no waits / arrives / reductions)
          const int kk = dry ? 0 : k - 1;
          const int n_save = n;
          const int nt = ztargets(dry ? DRYU : getu(kk), zt);
          const int j = kk % NXB;
          if (!dry) mbar_wait_cl(bars_s + (XCH + j) * 8, (kk / NXB) & 1);
          if (!dry) M8T(4 + 2 * kk);
          const __nv_bfloat16* ib = inter + j * (MAXT * 64);
          const uint4 b0 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c);
          const uint4 b1 = *reinterpret_cast<const uint4*>(ib + g * 64 + 16 * c + 8);
          float* zst = reinterpret_cast<float*>(smem + ZST_OFF) + warp * (MAXT * ZST_LD);
#pragma unroll 1
          for (int h = 0; h < 2; h++, n++) {
            const int slot = n % NSLOT;
            if (!dry) mbar_wait(bars_s + slot * 8, (n / NSLOT) & 1);
#pragma unroll
            for (int hb = 0; hb < NBAT; hb++) {
              float acc[4][4];
#pragma unroll
              for (int ii = 0; ii < 4; ii++) {
                const unsigned char* rec = ring + slot * STAGE + (RPW * warp + 4 * hb + ii) * QB;
                const uint4 q4 = *reinterpret_cast<const uint4*>(rec + lane * 16);
                const uint32_t sw = *reinterpret_cast<const unsigned short*>(rec + 512 + lane * 2);
                const uint32_t Sg = scale2(sw, 0), Sh = scale2(sw, 1);
                acc[ii][0] = acc[ii][1] = acc[ii][2] = acc[ii][3] = 0.f;
#pragma unroll
                for (int s = 0; s < 4; s++) {
                  uint32_t a0, a1, a2, a3;
                  dequant(sel4(q4, s), Sg, Sh, a0, a1, a2, a3);
                  const uint4& b = (s < 2) ? b0 : b1;
                  mma16816(acc[ii], a0, a1, a2, a3, (s & 1) ? b.z : b.x, (s & 1) ? b.w : b.y);
                }
              }
              __syncwarp();   // the previous batch's staged values are consumed
              stage_z(zst, acc, g, c, nt);
              __syncwarp();
              if (hb == NBAT - 1 && lane == 0 && !dry) mbar_arrive(bars_s + (NSLOT + slot) * 8);   // after the dependent stores
              const int rb = 16 * (128 * (int)rank + 64 * h + RPW * warp + 4 * hb);
#pragma unroll
              for (int i = 0; i < MAXT / 2; i++) {
                const int idx = lane + 32 * i;
                if (idx < 16 * nt) {
                  const float4 v = *reinterpret_cast<const float4*>(zst + (idx >> 4) * ZST_LD + 4 * (idx & 15));
                  if (!dry) red_add_v4(zt[i] + rb, v);
                }
              }
            }
          }
          if (dry) M8T(50); else if (kk < 16) M8T(32 + kk);
          __syncwarp();
          if (lane == 0 && !dry) mbar_arrive(bars_s + (IFR + j) * 8);   // done with buffer j
          if (dry) n = n_save;
        }
        if (!has) break;
      }
      M8T(59);
    }
    __syncwarp();
    cluster_sync();   // neither CTA leaves while its partner may still access its shared memory
    M8T(60);
    return;
  }
#endif
"""
anchor = '  asm volatile("griddepcontrol.wait;" ::: "memory");   // token rows and routing from the previous kernel\n'
rep(anchor, PW + anchor)

# ---- moeprep: early release (clear bit 1); clear bit 0 keeps its old meaning
rep("""        const float4 g0 = __ldg((const float4*)(gain + i0)), g1 = __ldg((const float4*)(gain + i0 + 4));
        PDL_WAIT(); PDL_TRIGGER();""", """        const float4 g0 = __ldg((const float4*)(gain + i0)), g1 = __ldg((const float4*)(gain + i0 + 4));
        if (clear & 2) PDL_TRIGGER();   // v252: release moe8 at entry (it reads nothing of ours before its own wait)
        PDL_WAIT(); if (!(clear & 2)) PDL_TRIGGER();""")
rep("""        if (clear) { reinterpret_cast<float4*>(pr)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(pr)[1] = make_float4(0.f, 0.f, 0.f, 0.f); }""",
    """        if (clear & 1) { reinterpret_cast<float4*>(pr)[0] = make_float4(0.f, 0.f, 0.f, 0.f); reinterpret_cast<float4*>(pr)[1] = make_float4(0.f, 0.f, 0.f, 0.f); }""")
rep("""    if (gw >= T) { PDL_WAIT(); PDL_TRIGGER(); return; }""",
    """    if (gw >= T) { if (clear & 2) PDL_TRIGGER(); PDL_WAIT(); if (!(clear & 2)) PDL_TRIGGER(); return; }""")
rep("""        if (pass == 1) { PDL_WAIT(); PDL_TRIGGER(); }""",
    """        if (pass == 0 && (clear & 2)) PDL_TRIGGER();
        if (pass == 1) { PDL_WAIT(); if (!(clear & 2)) PDL_TRIGGER(); }""")
rep("""        if (pass == 1 && clear) {   // persistent accumulator: zero for the next call (all lanes read their logits above)""",
    """        if (pass == 1 && (clear & 1)) {   // persistent accumulator: zero for the next call (all lanes read their logits above)""")
# ---- layer knobs
rep("_M8LTRIG = int(os.environ.get(\"MUSE_M8LTRIG\", \"1\"))   # moe8 releases dependents after its wait; moe8c hoists ids (v251)\n",
    "_M8LTRIG = int(os.environ.get(\"MUSE_M8LTRIG\", \"1\"))   # moe8 releases dependents after its wait; moe8c hoists ids (v251)\n"
    "_M8PW = int(os.environ.get(\"MUSE_M8PW\", \"1\"))   # moe8 T <= 8: pre-warm path (every role's dry iteration before the wait) (v252)\n"
    "_MPETRIG = int(os.environ.get(\"MUSE_MPETRIG\", \"1\"))   # moeprep releases moe8 at entry (v252)\n")
n0 = s.count("(_M8IDF << 43)")
assert n0 >= 3, n0
s = s.replace("(_M8IDF << 43)", "(_M8IDF << 43) | (_M8PW << 44)")
rep("""          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 1)
          if _MOE8 and T <= _MOE8_MAXT:""",
    """          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,
                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else 0) << 1))
          if _MOE8 and T <= _MOE8_MAXT:""")
# ETMA off by default (H200 ab60 / m8ab251: it loses)
rep("_M8ETMA = int(os.environ.get(\"MUSE_M8ETMA\", \"1\"))", "_M8ETMA = int(os.environ.get(\"MUSE_M8ETMA\", \"0\"))")
s = re.sub(r'"muse_layer_v251(_attn|_moe|_m8|_uk)?"', lambda m: f'"muse_layer_v252{m.group(1) or ""}"', s)
s = re.sub(r'"muse_layer_v251"', '"muse_layer_v252"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s), "moe8_run sites", n0)
