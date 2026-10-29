# p328 (on v315): cluster waits off the critical path.
#  attn_kernel (no hidden sort): wait right after the query/key/value prologue, while the first tiles land, instead of
#  right before the push (the wait costs ~0.15 us even when every CTA arrived long ago).
#  attn8g3: the consumers wait right after their first Q.K^T (tile landed), the gatherer after its loop; and the
#  consumer loop issues Q.K^T(it + 3) only when that tile exists.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, start_anchor=None, cnt=1):
    global s
    st = s.index(start_anchor) if start_anchor else 0
    i = s.index(old, st)
    s = s[:i] + new + s[i + len(old):]
A = "attn_kernel(Params p, int chunk) {"
rep("""  csync();
  if (has_new) patch_new();

  Acc1 a1;""", """  csync();
  if (has_new) patch_new();
  if constexpr (!HS) cluster_wait();   // every CTA's receive barrier initialized; costs ~0.15 us, hidden here

  Acc1 a1;""", A)
rep("""  // ---- 4. push this warp's partial rows to the CTAs that merge them
  cluster_wait();
""", """  // ---- 4. push this warp's partial rows to the CTAs that merge them
  if constexpr (HS) cluster_wait();   // (the sorter warps exit late: an early wait would stall on them)
""", A)
G = "attn8g3_kernel(Params p, int chunk) {"
rep("""    issue_qk(w);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {""", """    if (w < ntiles) issue_qk(w);
    wg_commit();
    wg_wait0();
    cluster_wait();   // every CTA's receive barrier initialized (hidden behind the first tile)
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {""", G)
rep("""      issue_qk(it + 3);
      wg_commit();
      wg_wait0();""", """      if (it + 3 < ntiles) issue_qk(it + 3);
      wg_commit();
      wg_wait0();""", G)
rep("""      // push: row (token 2*cwp + hf, head g) -> CTA row % C (thread pairs trade halves: 16-byte stores)
      cluster_wait();
""", """      // push: row (token 2*cwp + hf, head g) -> CTA row % C (thread pairs trade halves: 16-byte stores)
""", G)
rep("""  if (!(tid < 128)) cluster_wait();   // consumer 0 waited before its push""",
    """  if (is_gather) cluster_wait();   // the consumers waited after their first tile""", G)
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_v328"', s)
open(dst, "w").write(s)
print("ok")
