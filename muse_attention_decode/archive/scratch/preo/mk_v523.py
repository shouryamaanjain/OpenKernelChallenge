# v523 = v501 + PRE (compile-time, FX == 1 and D1F instances of attn_kernel): the decode prologue issues the page-table entries
# BEFORE the query/key/value rows (cp.async group order entries -> rows), so the first gathers wait only for the entries; the rows
# and the RoPE table are awaited after the gather issue (they feed the query prep only).
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v501.py").read()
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
ROWS_LAMBDA = """  constexpr bool PRE = (FX == 1) || D1F;   // entries before rows (no sorted mode on these instances)
  auto issue_rows = [&]() {   // q_len 1: the group's 16 query rows are 2 KB contiguous (one 16-byte chunk per thread), its new key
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
brep(ROWS_OLD, ROWS_LAMBDA)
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
src = src.replace('load_inline("muse_attn_v501"', 'load_inline("muse_attn_v523"')
open("/home/ubuntu/okc-work/muse_attention_decode/sub_v523.py", "w").write(src)
print("ok", len(src))
