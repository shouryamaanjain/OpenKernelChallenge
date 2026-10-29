# v313 = base + attn8q TRV instance: a transposer warpgroup (warps 20-23; warp 20 + w serves consumer warpgroup w)
# writes each tile's V^T into that warpgroup's buffer; the consumers' loop loses its ldmatrix/prmt/stmatrix transposes,
# proxy fence and per-tile warpgroup barrier (they wait on a V^T-full mbarrier and release the buffer after P.V).
# 768 threads: launch 80 registers, gatherer 64, transposers 32, consumers 104 (= the 65536 pool).
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
a = s.index("template <int CREG>   // consumer registers after setmaxnreg (gatherers drop to 40)")
z = s.index("// ---------------------------------------------------------------- q_len 8, one KV head per CTA", a)
k = s[a:z]
def rep(old, new, cnt=1):
    global k
    n = k.count(old)
    assert n == cnt, (n, old[:120])
    k = k.replace(old, new)
rep("""template <int CREG>   // consumer registers after setmaxnreg (gatherers drop to 40)
__global__ void __maxnreg__(96) attn8q_kernel(Params p, int chunk) {
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;""",
"""template <int CREG, bool TRV = false>   // consumer registers after setmaxnreg (gatherers drop to 40); TRV: transposer
// warps 20-23 (warp 20 + w serves consumer warpgroup w) write every tile's V^T, the consumers only wait for it
__global__ void __maxnreg__(TRV ? 80 : 96) attn8q_kernel(Params p, int chunk) {
  constexpr int L = 8, ROWS = 128, NQ = 128, NKV = 32;
  constexpr int NT = TRV ? NTQ + 128 : NTQ;   // threads
  // TRV: setmaxnreg only redistributes the CTA's launch allocation (768 x 80 = 61440): consumers 96 (no transpose
  // registers), gatherer 64, transposers 32
  constexpr int CINC = TRV ? 96 : CREG;""")
rep("""  const bool is_gather = warp_id >= 16;""",
"""  const bool is_gather = warp_id >= 16 && warp_id < 20;
  const bool is_trans = TRV && warp_id >= 20;""")
rep("""  __shared__ __align__(8) uint64_t idx_bar[2 * QS];   // page-table entries of tile tl landed (slot tl % (2*QS))
  const uint32_t idxb0 = smem_u32(idx_bar);""",
"""  __shared__ __align__(8) uint64_t idx_bar[2 * QS];   // page-table entries of tile tl landed (slot tl % (2*QS))
  const uint32_t idxb0 = smem_u32(idx_bar);
  __shared__ __align__(8) uint64_t vt_bar[8];         // TRV: V^T buffer w full [w], empty [4 + w]
  const uint32_t vtb0 = smem_u32(vt_bar);""")
rep("""      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(empty0 + 8 * i), "r"(2) : "memory");
    }
    for (int i = 0; i < 2 * QS; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(idxb0 + 8 * i), "r"(128) : "memory");""",
"""      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(empty0 + 8 * i), "r"(TRV ? 4 : 2) : "memory");
    }
    for (int i = 0; i < 2 * QS; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(idxb0 + 8 * i), "r"(128) : "memory");
    if (TRV) for (int i = 0; i < 8; i++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;\\n" :: "r"(vtb0 + 8 * i), "r"(1) : "memory");""")
rep("""    for (int k = q * NTQ + tid; k < nl; k += nparts * NTQ)""", """    for (int k = q * NT + tid; k < nl; k += nparts * NT)""")
# section 2: the transposers only shrink their registers (the consumers' prologue branch is theirs alone)
rep("""    for (int tl = QPD; tl < QIDX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * QS)));
  } else {
    cp_wait<0>();
    named_bar(5, 512);   // the consumers' prologue rows landed""",
"""    for (int tl = QPD; tl < QIDX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * QS)));
  } else if (is_trans) {
    asm volatile("setmaxnreg.dec.sync.aligned.u32 32;\\n" ::: "memory");   // 512 x 96 + 128 x 64 + 128 x 32 = 768 x 80
  } else {
    cp_wait<0>();
    named_bar(5, 512);   // the consumers' prologue rows landed""")
rep("""  named_bar(1, NTQ);    // the q staging (overlapping the V^T buffers) is consumed
  for (int k = tid; k < 4 * 32; k += NTQ)   // V^T rows 64..71: e4m3 ones (row sums of P)""",
"""  named_bar(1, NT);    // the q staging (overlapping the V^T buffers) is consumed
  for (int k = tid; k < 4 * 32; k += NT)   // V^T rows 64..71: e4m3 ones (row sums of P)""")
# gatherer end + transposer branch
rep("""    cp_wait<0>();
    named_bar(14, NTQ);   // re-grow only after every consumer grew its registers (else a deadlock)
    asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\\n" ::: "memory");
  } else {
    if (CREG == 112) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\\n" ::: "memory");
    else asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\\n" ::: "memory");
    named_arrive(14, NTQ);""",
"""    cp_wait<0>();
    named_bar(14, NT);   // re-grow only after every consumer grew its registers (else a deadlock)
    if (TRV) asm volatile("setmaxnreg.inc.sync.aligned.u32 80;\\n" ::: "memory");
    else asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\\n" ::: "memory");
  } else if (is_trans) {
    // ---- 3t. transposer warp tw serves consumer warpgroup tw (head th, parity tpar): for its tiles tpar, tpar + 2, ...
    // the consumers' V transpose (all 8 units by one warp) into that warpgroup's V^T buffer, once the tile landed and
    // the buffer's previous tile was consumed by its P.V; then V^T full + this warp's release of the ring slot
    const int tw = warp_id - 20, th = tw >> 1, tpar = tw & 1;
    // the 8 units (16 keys x 32 dims each) of the consumers' mapping: unit (kb, cd) loads at row kb + sr0, chunk
    // 4 th + cd + (lane >> 4) (128B swizzle: ^ lane & 7) and stores at V^T row n0 + 16 cd, key chunk dc = kb / 16 (64B
    // swizzle: ^ (n0 >> 1) & 3); kb = 32 adds 4096 to the load, cd = 2 adds 2048 to the store, the unit's second half
    // (16 keys on) adds 2048 to the load and flips bit 4 of the store
    const int sr0 = (lane & 7) + 8 * ((lane >> 3) & 1);
    uint32_t tlA = sr0 * 128 + (((4 * th + (lane >> 4)) ^ (lane & 7)) << 4);
    uint32_t tlB = sr0 * 128 + (((4 * th + 2 + (lane >> 4)) ^ (lane & 7)) << 4);
    const int n0 = 16 * ((lane >> 3) >> 1) + 8 * ((lane >> 3) & 1) + (lane & 7);
    const uint32_t vrow = smem_u32(vtp) + tw * VT_BYTES + n0 * 64, mm = (n0 >> 1) & 3;
    uint32_t tsA = vrow + (mm << 4), tsB = vrow + ((2 ^ mm) << 4);
    const uint32_t vfull = vtb0 + 8 * tw, vempty = vtb0 + 8 * (4 + tw);
    int sl = tpar, kq = 0;
    #pragma unroll 1
    for (int it = tpar; it < ntiles; it += 2, kq++) {
      mbar_wait_cta(full0 + 8 * sl, (it / QS) & 1);       // tile it landed
      if (kq > 0) mbar_wait_cta(vempty, (kq - 1) & 1);    // P.V of the buffer's previous tile done
      const uint32_t sV = ring_u + sl * QSLOT + 2 * KT_BYTES;   // V half-slot: 128-byte rows of both heads
      asm volatile("" : "+r"(tsA), "+r"(tsB), "+r"(tlA), "+r"(tlB));   // keep 4 bases, not 8+ hoisted (spilled) addresses
      #pragma unroll
      for (int c4 = 0; c4 < 4; c4++) {
        const uint32_t la = sV + ((c4 & 2) ? tlB : tlA) + ((c4 & 1) ? 4096u : 0u);
        const uint32_t sa = ((c4 & 1) ? tsB : tsA) + ((c4 & 2) ? 2048u : 0u);
        uint32_t tv[2][4];
        #pragma unroll
        for (int ui = 0; ui < 2; ui++)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
                       : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(la + 2048 * ui));
        #pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
          const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\\n"
                       :: "r"(sa ^ (16u * ui)), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
        }
      }
      fence_async_smem();   // the V^T stores -> async proxy (wgmma reads them)
      __syncwarp();
      if (lane == 0) {
        mbar_arrive(vfull);
        mbar_arrive(empty0 + 8 * sl);   // this warp's V reads of the slot are done
      }
      sl += 2;
      if (sl >= QS) sl -= QS;
    }
    named_bar(14, NT);   // re-grow only after every consumer grew its registers
    asm volatile("setmaxnreg.inc.sync.aligned.u32 80;\\n" ::: "memory");
  } else {
    if (CINC == 112) asm volatile("setmaxnreg.inc.sync.aligned.u32 112;\\n" ::: "memory");
    else if (CINC == 104) asm volatile("setmaxnreg.inc.sync.aligned.u32 104;\\n" ::: "memory");
    else asm volatile("setmaxnreg.inc.sync.aligned.u32 96;\\n" ::: "memory");
    named_arrive(14, NT);""")
# consumers: no transposes under TRV
rep("""    uint32_t ldo0, sto0;
    {""", """    uint32_t ldo0 = 0, sto0 = 0;
    if (!TRV) {""")
rep("""      uint32_t tv[2][4];
      {
        const uint32_t sV = ring_u + sl * QSLOT + 2 * KT_BYTES;   // V half-slot: 128-byte rows of both heads""",
"""      uint32_t tv[2][4];
      if (!TRV) {
        const uint32_t sV = ring_u + sl * QSLOT + 2 * KT_BYTES;   // V half-slot: 128-byte rows of both heads""")
rep("""      #pragma unroll
      for (int ui = 0; ui < 2; ui++) {
        const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
        const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\\n"
                     :: "r"(vtw + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
      }
      if (it + 2 < ntiles) mbar_wait_cta(full0 + 8 * sl2, ((it + 2) / QS) & 1);   // tile it + 2 landed
      fence_async_smem();          // this warpgroup's V^T stores and tile it + 2's copies -> async proxy (wgmma reads)
      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's V reads done
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * sl);""",
"""      if (!TRV) {
        #pragma unroll
        for (int ui = 0; ui < 2; ui++) {
          const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
          const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\\n"
                       :: "r"(vtw + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
        }
      }
      if (it + 2 < ntiles) mbar_wait_cta(full0 + 8 * sl2, ((it + 2) / QS) & 1);   // tile it + 2 landed
      fence_async_smem();          // this warpgroup's V^T stores and tile it + 2's copies -> async proxy (wgmma reads)
      if (TRV) {
        mbar_wait_cta(vtb0 + 8 * w, (it >> 1) & 1);                   // V^T(it) written by this warpgroup's transposer
        if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * sl);           // Q.K^T(it) (completed last iteration) read K
      } else {
        named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's V reads done
        if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * sl);
      }""")
rep("""      issue_qk(sl2);
      wg_commit();
      wg_wait0();
      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
      sl = sl2;
    }""",
"""      issue_qk(sl2);
      wg_commit();
      wg_wait0();
      if (TRV && (tid & 127) == 0) mbar_arrive(vtb0 + 8 * (4 + w));   // P.V(it) read the V^T buffer
      fence_f(o);
      fence_u16(sh);
      fence_u4(pr[0]); fence_u4(pr[1]);
      sl = sl2;
    }""")
rep("""    asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\\n" ::: "memory");
  }
  if (is_gather) cluster_wait();""",
"""    if (TRV) asm volatile("setmaxnreg.dec.sync.aligned.u32 80;\\n" ::: "memory");
    else asm volatile("setmaxnreg.dec.sync.aligned.u32 96;\\n" ::: "memory");
  }
  if (is_gather || is_trans) cluster_wait();""")
rep("""  for (int r0 = 0; r0 < nmine; r0 += NTQ / 16) {""", """  for (int r0 = 0; r0 < nmine; r0 += NT / 16) {""")
rep("""  for (int r0 = 0; r0 < nmine; r0 += NTQ / 8) {""", """  for (int r0 = 0; r0 < nmine; r0 += NT / 8) {""")
s = s[:a] + k + s[z:]
# host: TRV instance (flag bit 27)
old = """      cfg.blockDim = dim3(NTQ, 1, 1);
      cfg.dynamicSmemBytes = smemq;
      p.pt_prefetch = pt_prefetch & 1;
      auto kq = (pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>;"""
assert s.count(old) == 1
s = s.replace(old, """      const bool trv = (pt_prefetch & 134217728) && !(pt_prefetch & 131072);   // bit 27: transposer warpgroup
      cfg.blockDim = dim3(trv ? NTQ + 128 : NTQ, 1, 1);
      cfg.dynamicSmemBytes = smemq;
      p.pt_prefetch = pt_prefetch & 1;
      auto kq = trv ? attn8q_kernel<104, true> : ((pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>);""")
old = "ATTN8Q = True            # q_len 8 long full attention: four one-head consumers (attn8q) instead of attn8v\n"
assert s.count(old) == 1
s = s.replace(old, old + "ATTN8Q_TRV = True        # ... with a transposer warpgroup writing the consumers' V^T (flag bit 27)\n")
old = "| ((65536 | (131072 if Q_CREG == 112 else 0) if ATTN8Q else 32768) if (length == 8 and not cfg[\"window\"] and batch in SPLITPROD_BATCHES) else 0)"
assert s.count(old) == 1
s = s.replace(old, "| ((65536 | (131072 if Q_CREG == 112 else 0) | (134217728 if ATTN8Q_TRV else 0) if ATTN8Q else 32768) if (length == 8 and not cfg[\"window\"] and batch in SPLITPROD_BATCHES) else 0)")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
