# p327 (on p326): the cluster wait moves to the gatherer warpgroup right after its last gathers (off the critical path:
# the consumers are ordered after it by the CTA barrier that follows the staging); push addresses are computed before
# that barrier (r % C, r / C divisions by the runtime cluster size)
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
k0 = s.index("attn8g3_kernel(Params p, int chunk) {")
def rep(old, new, cnt=1):
    global s
    i = s.index(old, k0)
    assert s.count(old, k0, k0 + 200000) >= 1, old[:60]
    s = s[:i] + new + s[i + len(old):]
rep("""    cp_wait<0>();
  } else {
    // ---- 3c. consumers""", """    cp_wait<0>();
    cluster_wait();   // every CTA's receive barrier initialized (the consumers' pushes follow the CTA barrier below)
  } else {
    // ---- 3c. consumers""")
rep("""  __syncthreads();   // every warpgroup's partial staged (the gatherer joins here)
  cluster_wait();    // every CTA's receive barrier initialized, before any push
  {   // the CTA's merged rows: thread (row r, 16-byte chunk c) -> CTA r % C, one 16-byte st.async per thread
    const int r = tid >> 3, c = tid & 7;
""", """  const int r = tid >> 3, c = tid & 7;
  const uint32_t pdst = map_rank(smem_u32(RX) + ((rank * nmine_max + r / C) * PSTR_H1) * 4 + c * 16, r % C);
  const uint32_t pbar = map_rank(rxbar, r % C);
  __syncthreads();   // every warpgroup's partial staged (the gatherer joins here, after the cluster wait)
  {   // the CTA's merged rows: thread (row r, 16-byte chunk c) -> CTA r % C, one 16-byte st.async per thread
""")
rep("""    const int d = r % C, ri = r / C;
    const uint32_t dst = map_rank(smem_u32(RX) + ((rank * nmine_max + ri) * PSTR_H1) * 4, d);
    const uint32_t bar = map_rank(rxbar, d);
    st_async_v4u(dst + c * 16, ov, bar);
    if (c == 0) st_async_v2(dst + 32 * 4, OFFSET, W, bar);   // the owner's weight l 2^(m - OFFSET) = W
""", """    st_async_v4u(pdst, ov, pbar);
    if (c == 0) st_async_v2(pdst + 32 * 4, OFFSET, W, pbar);   // the owner's weight l 2^(m - OFFSET) = W
""")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_v327"', s)
open(dst, "w").write(s)
print("ok")
