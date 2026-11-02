# v526 = v501 + SPL (attn_kernel template bool SPL; host bit 50; SLIDE_SPL / D1F_SPL): split decode prologue for decode16/32 sliding
# (FX 1) and decode1 full (D1F): warps 0-1 issue only the page-table entries and signal them on their own mbarrier (cp.async
# arrive), warps 2-3 issue the q/k/v rows, gates, cache rows, RoPE frequencies; the first gathers wait for the entries only, the
# rows + RoPE table are awaited after the gather issue (query prep). Keeps the rows issued at entry (unlike PRE).
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v501.py").read()
def rep(old, new, cnt=1):
    global src
    n = src.count(old); assert n == cnt, (n, old[:100]); src = src.replace(old, new)
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool E2D = false, bool TLBW = false>   // TLBW",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool E2D = false, bool TLBW = false, bool SPL = false>   // SPL: split prologue (FX 1 / D1F); TLBW")
A0 = "__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {"
i0 = src.index(A0); i1 = src.index("\n}\n", i0)
seg = src[i0:i1]
def brep(old, new, cnt=1):
    global seg
    n = seg.count(old); assert n == cnt, (n, old[:100]); seg = seg.replace(old, new)
# 1. the entries barrier (in the sorted mode's ptbar slot, unused on these instances): init at entry, then a CTA barrier
brep("""  const int s = __ldg(p.seq_lens + b);
""", """  const int s = __ldg(p.seq_lens + b);
  const uint32_t ebar = smem_u32(newkv + L * 256 + 72);   // SPL: the first tiles' page-table entries landed (64 cp.async arrivals)
  if constexpr (SPL) {
    if (tid == 0) { mbar_init(ebar, TILE); asm volatile("fence.mbarrier_init.release.cluster;\\n" ::: "memory"); }
    __syncthreads();
  }
""")
# 2. rows issued by warps 2-3 only in SPL mode (warps 0-1 issue the entries)
brep("""    const __nv_bfloat16* qrow = p.qkv + tok0 * p.qkv_stride;
    cp_async16f(smem_u32(qstg + tid * 16), qrow + grp * 16 * 64 + tid * 8);
    if (tid < 32) cp_async16f(smem_u32(kvstg + tid * 16), qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8);
    else if (tid == 32) cp_async8(smem_u32(scl), p.cache_loc + tok0);
    else if (tid >= 40 && tid < 48) { if (rope) cp_async16f(smem_u32(sinv + 4 * (tid - 40)), p.inv_freq + 4 * (tid - 40)); }
    const __nv_bfloat16* grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
    for (int k = tid; k < nmine * 8; k += NTHR)
      cp_async16f(smem_u32(gs + k * 16), grow + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);
""", """    const __nv_bfloat16* qrow = p.qkv + tok0 * p.qkv_stride;
    if constexpr (SPL) {   // warps 2-3 (threads 64..127): every row copy; warps 0-1 keep their cp.async groups for the entries
      if (tid >= 64) {
        const int u = tid - 64;
        cp_async16f(smem_u32(qstg + u * 16), qrow + grp * 16 * 64 + u * 8);
        cp_async16f(smem_u32(qstg + (u + 64) * 16), qrow + grp * 16 * 64 + (u + 64) * 8);
        if (u < 32) cp_async16f(smem_u32(kvstg + u * 16), qrow + p.Hq * 64 + (u >> 4) * p.Hkv * 64 + grp * HG * 64 + (u & 15) * 8);
        else if (u == 32) cp_async8(smem_u32(scl), p.cache_loc + tok0);
        else if (u >= 40 && u < 48) { if (rope) cp_async16f(smem_u32(sinv + 4 * (u - 40)), p.inv_freq + 4 * (u - 40)); }
        const __nv_bfloat16* grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
        for (int k = u; k < nmine * 8; k += 64)
          cp_async16f(smem_u32(gs + k * 16), grow + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);
      }
    } else {
    cp_async16f(smem_u32(qstg + tid * 16), qrow + grp * 16 * 64 + tid * 8);
    if (tid < 32) cp_async16f(smem_u32(kvstg + tid * 16), qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8);
    else if (tid == 32) cp_async8(smem_u32(scl), p.cache_loc + tok0);
    else if (tid >= 40 && tid < 48) { if (rope) cp_async16f(smem_u32(sinv + 4 * (tid - 40)), p.inv_freq + 4 * (tid - 40)); }
    const __nv_bfloat16* grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
    for (int k = tid; k < nmine * 8; k += NTHR)
      cp_async16f(smem_u32(gs + k * 16), grow + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);
    }
""")
# 3. entries issued -> warps 0-1 arrive on ebar when their copies land
brep("""  } else for (int tl = 0; tl < (D1S ? 2 : 2 * STAGES - 1); tl++) issue_idx(tl);
  cp_commit();
""", """  } else for (int tl = 0; tl < (D1S ? 2 : 2 * STAGES - 1); tl++) issue_idx(tl);
  cp_commit();
  if constexpr (SPL) { if (tid < TILE) cp_async_arrive(ebar); }   // (threads 0..63 issued only entries)
""")
# 4. waits: SPL waits for the entries only before the gathers; rows + RoPE table after the gather issue
RW_OLD = """  const bool has_new = p1 > s;
  cp_wait<1>();
  csync();
  if (rope) {
    for (int k = tid; k < L * 32; k += NTHR) {
      const int j = k >> 5, i = k & 31;
      float sn, cn;
      sincosf((float)(s + j) * sinv[i], &sn, &cn);
      sct[2 * k] = cn;
      sct[2 * k + 1] = sn;
    }
  }
  cp_wait<0>();
  csync();
"""
RW_NEW = """  const bool has_new = p1 > s;
  auto rope_table = [&]() {
    if (rope) {
      for (int k = tid; k < L * 32; k += NTHR) {
        const int j = k >> 5, i = k & 31;
        float sn, cn;
        sincosf((float)(s + j) * sinv[i], &sn, &cn);
        sct[2 * k] = cn;
        sct[2 * k + 1] = sn;
      }
    }
  };
  if constexpr (!SPL) {
    cp_wait<1>();
    csync();
    rope_table();
    cp_wait<0>();
    csync();
  } else {
    mbar_wait(ebar, 0);   // the entries of the first 2 STAGES - 1 tiles (the rows may still be in flight)
  }
"""
brep(RW_OLD, RW_NEW)
brep("""  for (int tl = 0; tl < (D1S ? 2 : STAGES - 1); tl++) { issue_gather(tl, false); cp_commit(); }
""", """  for (int tl = 0; tl < (D1S ? 2 : STAGES - 1); tl++) { issue_gather(tl, false); cp_commit(); }
  if constexpr (SPL) {   // the rows (each thread's groups older than its STAGES - 1 gather groups), then the RoPE table
    cp_wait<STAGES - 1>();
    csync();
    rope_table();
    csync();
  }
""")
src = src[:i0] + seg + src[i1:]
# host: SPL instances (bit 50)
rep("""  if (l1st == 2 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 7) kern = attn_kernel<1, 2, true, false, false, false, false, 7, 1>;   // decode32 sliding, 2 stages""",
    """  if (l1st == 2 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 7) kern = attn_kernel<1, 2, true, false, false, false, false, 7, 1>;   // decode32 sliding, 2 stages
  if (((pt_prefetch >> 50) & 1) && l1st == 3 && window != 0 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 8) kern = attn_kernel<1, 3, true, false, false, false, false, 8, 1, false, false, true>;   // + SPL
  if (((pt_prefetch >> 50) & 1) && l1st == 2 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 7) kern = attn_kernel<1, 2, true, false, false, false, false, 7, 1, false, false, true>;   // + SPL""")
rep("""                                                                  : (tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>));   // bit 25: TLB warm-up""",
    """                                                                  : (((pt_prefetch >> 50) & 1) ? (tcm ? attn_kernel<1, 3, true, false, false, false, true, 0, 0, false, false, true> : attn_kernel<1, 3, false, false, false, false, true, 0, 0, false, false, true>)
                                                                                                : (tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>)));   // bit 25: TLB warm-up; bit 50: SPL""")
rep("SLIDE_ST2 = (32,)       # decode16/32 sliding: 2-stage tile ring for these batch sizes (bit 13)",
    "SLIDE_ST2 = (32,)       # decode16/32 sliding: 2-stage tile ring for these batch sizes (bit 13)\nSLIDE_SPL = True        # decode16/32 sliding: split prologue (entries on warps 0-1 + own mbarrier, rows on warps 2-3; bit 50)\nD1F_SPL = True          # decode1 full: the same (bit 50)")
rep("""                  | (8192 if (length == 1 and cfg["window"] and batch in SLIDE_ST2 and page == 1 and hkv == 2 and cfg["rope_theta"] and C in (7, 8) and not oneh) else 0)""",
    """                  | (8192 if (length == 1 and cfg["window"] and batch in SLIDE_ST2 and page == 1 and hkv == 2 and cfg["rope_theta"] and C in (7, 8) and not oneh) else 0)
                  | ((1 << 50) if (length == 1 and ((SLIDE_SPL and cfg["window"] and batch in (16, 32) and page == 1 and hkv == 2 and cfg["rope_theta"] and C in (7, 8) and not oneh) or (D1F_SPL and not cfg["window"] and batch == 1))) else 0)""")
rep('load_inline("muse_attn_v501"', 'load_inline("muse_attn_v526"')
open("/home/ubuntu/okc-work/muse_attention_decode/sub_v526.py", "w").write(src)
print("ok", len(src))
