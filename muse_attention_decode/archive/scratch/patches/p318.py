# v318 = base + attn8g3 NC2 mode for verify1 sliding: clusters of 16 per KV head (2 tiles per CTA), consumer warpgroups 0
# and 1 take tiles w, w + 2, ... (warpgroup 2 idles), a 2-way instead of 3-way consumer merge.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
a = s.index("template <bool FULL, bool V1S = false, bool V1F = false>"); z = s.index("def _module():")
k = s[a:z]
def rep(old, new, cnt=1):
    global k
    assert k.count(old) == cnt, (k.count(old), old[:100])
    k = k.replace(old, new)
rep("template <bool FULL, bool V1S = false, bool V1F = false>", "template <bool FULL, bool V1S = false, bool V1F = false, bool NC2 = false>")
rep("""    issue_qk(w);
    wg_commit();
    wg_wait0();
    #pragma unroll 1
    for (int it = w; it < ntiles; it += 3) {""", """    constexpr int NCW = NC2 ? 2 : 3;   // consumer warpgroups taking tiles (NC2: warpgroup 2 idles)
    const int nt_w = (NC2 && w == 2) ? 0 : ntiles;
    if (!(NC2 && w == 2)) {
      issue_qk(w);
      wg_commit();
      wg_wait0();
    }
    #pragma unroll 1
    for (int it = w; it < nt_w; it += NCW) {""")
rep("""      issue_qk(it + 3);
      wg_commit();
      wg_wait0();""", """      issue_qk(it + NCW);
      wg_commit();
      wg_wait0();""")
rep("""    if (w > 0) {
      float* my = stg + (w - 1) * 38 * 128;""", """    if (w > 0 && !(NC2 && w == 2)) {
      float* my = stg + (w - 1) * 38 * 128;""")
rep("""        float mk[3], wk[3];
        mk[0] = m[hf];
        #pragma unroll
        for (int k = 1; k < 3; k++) mk[k] = stg[((k - 1) * 38 + 36 + hf) * 128 + wtid];
        const float mm = fmaxf(fmaxf(mk[0], mk[1]), mk[2]);
        #pragma unroll
        for (int k = 0; k < 3; k++) wk[k] = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - mm);""", """        float mk[3], wk[3];
        mk[0] = m[hf];
        #pragma unroll
        for (int k = 1; k < NCW; k++) mk[k] = stg[((k - 1) * 38 + 36 + hf) * 128 + wtid];
        const float mm = NC2 ? fmaxf(mk[0], mk[1]) : fmaxf(fmaxf(mk[0], mk[1]), mk[2]);
        #pragma unroll
        for (int k = 0; k < NCW; k++) wk[k] = (mk[k] == -INFINITY) ? 0.f : ex2(mk[k] - mm);""")
rep("""            #pragma unroll
            for (int k = 1; k < 3; k++) v = fmaf(stg[((k - 1) * 38 + c) * 128 + wtid], wk[k], v);""", """            #pragma unroll
            for (int k = 1; k < NCW; k++) v = fmaf(stg[((k - 1) * 38 + c) * 128 + wtid], wk[k], v);""")
rep("""    if (window != 0 && B == 1 && K == 1 && Hkv == 2 && page_shift == 0 && rope) k3 = attn8g3_kernel<false, true>;   // verify1 sliding""",
"""    if (window != 0 && B == 1 && K == 1 && Hkv == 2 && page_shift == 0 && rope)   // verify1 sliding
      k3 = (C == 16) ? attn8g3_kernel<false, true, false, true> : attn8g3_kernel<false, true>;""")
s = s[:a] + k + s[z:]
old = "SLIDE8_C = {1: 12}      # q_len 8 sliding windows: cluster size override per batch (one KV head per CTA)"
assert s.count(old) == 1
s = s.replace(old, "SLIDE8_C = {1: 16}      # q_len 8 sliding windows: cluster size override per batch (one KV head per CTA); batch 1: 16 = NC2 mode")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
