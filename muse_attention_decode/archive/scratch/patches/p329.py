# p329 (on v315): (1) attn8g3 / attn8g issue Q.K^T only for tiles that exist (the trailing one read another slot and
# lengthened the last wait: ~0.1 us on verify1 sliding's single-tile critical path); (2) their key masks per row as one
# unsigned range test (keys [lo, hi): (unsigned)(key - lo) < hi - lo) instead of four compares per key.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, anchor):
    global s
    st = s.index(anchor)
    i = s.index(old, st)
    s = s[:i] + new + s[i + len(old):]
G3 = "attn8g3_kernel(Params p, int chunk) {"
G = "attn8g_kernel(Params p, int chunk) {"
rep("""    issue_qk(w);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {""", """    if (w < ntiles) issue_qk(w);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {""", G3)
rep("""      issue_qk(it + 3);
      wg_commit();
      wg_wait0();""", """      if (it + 3 < ntiles) issue_qk(it + 3);
      wg_commit();
      wg_wait0();""", G3)
old_mask_g3 = """        #pragma unroll
        for (int i = 0; i < 8; i++)
          #pragma unroll
          for (int r = 0; r < 2; r++) {
            const int kp = pos0 + 8 * i + 2 * t, j = 2 * cwp + r;
            const bool ok0 = kp >= p0 && kp < p1 && kp <= s + j && (window == 0 || kp > s + j - window);
            const bool ok1 = kp + 1 >= p0 && kp + 1 < p1 && kp + 1 <= s + j && (window == 0 || kp + 1 > s + j - window);
            const uint32_t keep = (ok0 ? 0x0000ffffu : 0u) | (ok1 ? 0xffff0000u : 0u);
            sh[2 * i + r] = (sh[2 * i + r] & keep) | (0xfc00fc00u & ~keep);
          }"""
new_mask_g3 = """        #pragma unroll
        for (int r = 0; r < 2; r++) {   // row r (token j) keeps keys [lo, hi): one unsigned range test per key
          const int j = 2 * cwp + r;
          const int lo = window ? max(p0, s + j - window + 1) : p0, hi = min(p1, s + j + 1);
          const int a = lo - (pos0 + 2 * t);
          const uint32_t u = hi > lo ? (uint32_t)(hi - lo) : 0u;
          #pragma unroll
          for (int i = 0; i < 8; i++) {
            const bool ok0 = (uint32_t)(8 * i - a) < u, ok1 = (uint32_t)(8 * i + 1 - a) < u;
            const uint32_t keep = (ok0 ? 0x0000ffffu : 0u) | (ok1 ? 0xffff0000u : 0u);
            sh[2 * i + r] = (sh[2 * i + r] & keep) | (0xfc00fc00u & ~keep);
          }
        }"""
rep(old_mask_g3, new_mask_g3, G3)
rep("""    issue_qk(cw);
    wg_commit();
    wg_wait0();""", """    if (cw < ntiles) issue_qk(cw);
    wg_commit();
    wg_wait0();""", G)
rep("""      issue_pv(it);
      issue_qk(it + 2);""", """      issue_pv(it);
      if (it + 2 < ntiles) issue_qk(it + 2);""", G)
old_mask_g = old_mask_g3.replace("j = 2 * cwp + r", "j = 2 * warp + r").replace("(window == 0 || kp > s + j - window)", "(p.window == 0 || kp > s + j - p.window)").replace("(window == 0 || kp + 1 > s + j - window)", "(p.window == 0 || kp + 1 > s + j - p.window)")
new_mask_g = new_mask_g3.replace("j = 2 * cwp + r", "j = 2 * warp + r").replace("const int lo = window ? max(p0, s + j - window + 1) : p0", "const int lo = p.window ? max(p0, s + j - p.window + 1) : p0")
rep(old_mask_g, new_mask_g, G)
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_v329"', s)
open(dst, "w").write(s)
print("ok")
