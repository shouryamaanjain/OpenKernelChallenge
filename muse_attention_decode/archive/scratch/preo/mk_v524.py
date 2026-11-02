# v524 = v501 + PRE as a template switch (attn_kernel template bool PRE, host bit 51, Python SLIDE_PRE / D1F_PRE): decode16/32
# sliding (FX 1) and decode1 full (D1F) instances can issue the page-table entries before the q/k/v rows (cp.async group order
# entries -> rows), so the first gathers wait only for the entries; rows + RoPE table are awaited after the gather issue.
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v501.py").read()
def rep(old, new, cnt=1):
    global src
    n = src.count(old); assert n == cnt, (n, old[:100]); src = src.replace(old, new)
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool E2D = false, bool TLBW = false>   // TLBW",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool E2D = false, bool TLBW = false, bool PRE = false>   // PRE: entries before rows (FX 1 / D1F); TLBW")
A0 = "__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {"
i0 = src.index(A0); i1 = src.index("\n}\n", i0)
seg = src[i0:i1]
def brep(old, new, cnt=1):
    global seg
    n = seg.count(old); assert n == cnt, (n, old[:100]); seg = seg.replace(old, new)
ROWS_OLD = """  {   // q_len 1: the group's 16 query rows are 2 KB contiguous (one 16-byte chunk per thread), its new key
      // and value rows 256 B each (threads 0..31); then the cache row, RoPE frequencies, gates
    static_assert(L == 1 && NTHR == 128, "q_len 1 prologue");
    const __nv_bfloat16* qrow = p.qkv + tok0 * p.qkv_stride;
    cp_async16f(smem_u32(qstg + tid * 16), qrow + grp * 16 * 64 + tid * 8);
    if (tid < 32) cp_async16f(smem_u32(kvstg + tid * 16), qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8);
    else if (tid == 32) cp_async8(smem_u32(scl), p.cache_loc + tok0);
    else if (tid >= 40 && tid < 48) { if (rope) cp_async16f(smem_u32(sinv + 4 * (tid - 40)), p.inv_freq + 4 * (tid - 40)); }
    const __nv_bfloat16* grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
    for (int k = tid; k < nmine * 8; k += NTHR)
      cp_async16f(smem_u32(gs + k * 16), grow + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);
  }
  cp_commit();
"""
ROWS_NEW = """  auto issue_rows = [&]() {   // q_len 1: the group's 16 query rows are 2 KB contiguous (one 16-byte chunk per thread), its new key
      // and value rows 256 B each (threads 0..31); then the cache row, RoPE frequencies, gates
    static_assert(L == 1 && NTHR == 128, "q_len 1 prologue");
    const __nv_bfloat16* qrow = p.qkv + tok0 * p.qkv_stride;
    cp_async16f(smem_u32(qstg + tid * 16), qrow + grp * 16 * 64 + tid * 8);
    if (tid < 32) cp_async16f(smem_u32(kvstg + tid * 16), qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8);
    else if (tid == 32) cp_async8(smem_u32(scl), p.cache_loc + tok0);
    else if (tid >= 40 && tid < 48) { if (rope) cp_async16f(smem_u32(sinv + 4 * (tid - 40)), p.inv_freq + 4 * (tid - 40)); }
    const __nv_bfloat16* grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
    for (int k = tid; k < nmine * 8; k += NTHR)
      cp_async16f(smem_u32(gs + k * 16), grow + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);
    cp_commit();
  };
  if constexpr (!PRE) issue_rows();
"""
brep(ROWS_OLD, ROWS_NEW)
brep("""  } else for (int tl = 0; tl < (D1S ? 2 : 2 * STAGES - 1); tl++) issue_idx(tl);
  cp_commit();
  const float cs = p.qk_scale * ks * 1.4426950408889634f;""",
"""  } else for (int tl = 0; tl < (D1S ? 2 : 2 * STAGES - 1); tl++) issue_idx(tl);
  cp_commit();
  if constexpr (PRE) issue_rows();   // rows after the entries: cp.async groups complete in order
  const float cs = p.qk_scale * ks * 1.4426950408889634f;""")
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
  if constexpr (!PRE) {
    cp_wait<1>();
    csync();
    rope_table();
    cp_wait<0>();
    csync();
  } else {
    cp_wait<1>();   // the entries (the rows are the newer group)
    csync();
  }
"""
brep(RW_OLD, RW_NEW)
brep("""  for (int tl = 0; tl < (D1S ? 2 : STAGES - 1); tl++) { issue_gather(tl, false); cp_commit(); }
""", """  for (int tl = 0; tl < (D1S ? 2 : STAGES - 1); tl++) { issue_gather(tl, false); cp_commit(); }
  if constexpr (PRE) {   // the rows (older than the STAGES - 1 gather groups), then the RoPE table, before the query prep
    cp_wait<STAGES - 1>();
    csync();
    rope_table();
    csync();
  }
""")
src = src[:i0] + seg + src[i1:]
# host: PRE instances for decode16 sliding (3 stages, C 8), decode32 sliding (2 stages, C 7), decode1 full (3 stages)
rep("""  if (l1st == 2 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 7) kern = attn_kernel<1, 2, true, false, false, false, false, 7, 1>;   // decode32 sliding, 2 stages""",
    """  if (l1st == 2 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 7) kern = attn_kernel<1, 2, true, false, false, false, false, 7, 1>;   // decode32 sliding, 2 stages
  if (((pt_prefetch >> 51) & 1) && l1st == 3 && window != 0 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 8) kern = attn_kernel<1, 3, true, false, false, false, false, 8, 1, false, false, true>;   // + PRE
  if (((pt_prefetch >> 51) & 1) && l1st == 2 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 7) kern = attn_kernel<1, 2, true, false, false, false, false, 7, 1, false, false, true>;   // + PRE""")
rep("""                                                                  : (tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>));   // bit 25: TLB warm-up""",
    """                                                                  : (((pt_prefetch >> 51) & 1) ? (tcm ? attn_kernel<1, 3, true, false, false, false, true, 0, 0, false, false, true> : attn_kernel<1, 3, false, false, false, false, true, 0, 0, false, false, true>)
                                                                                                : (tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>)));   // bit 25: TLB warm-up; bit 51: PRE""")
rep("SLIDE_ST2 = (32,)       # decode16/32 sliding: 2-stage tile ring for these batch sizes (bit 13)",
    "SLIDE_ST2 = (32,)       # decode16/32 sliding: 2-stage tile ring for these batch sizes (bit 13)\nSLIDE_PRE = False       # decode16/32 sliding: page-table entries before the q/k/v rows in the prologue (bit 51)\nD1F_PRE = False         # decode1 full: the same (bit 51)")
rep("""                  | (8192 if (length == 1 and cfg["window"] and batch in SLIDE_ST2 and page == 1 and hkv == 2 and cfg["rope_theta"] and C in (7, 8) and not oneh) else 0)""",
    """                  | (8192 if (length == 1 and cfg["window"] and batch in SLIDE_ST2 and page == 1 and hkv == 2 and cfg["rope_theta"] and C in (7, 8) and not oneh) else 0)
                  | ((1 << 51) if (length == 1 and ((SLIDE_PRE and cfg["window"] and batch in (16, 32) and page == 1 and hkv == 2 and cfg["rope_theta"] and C in (7, 8) and not oneh) or (D1F_PRE and not cfg["window"] and batch == 1))) else 0)""")
rep('load_inline("muse_attn_v501"', 'load_inline("muse_attn_v524"')
open("/home/ubuntu/okc-work/muse_attention_decode/sub_v524.py", "w").write(src)
print("ok", len(src))
