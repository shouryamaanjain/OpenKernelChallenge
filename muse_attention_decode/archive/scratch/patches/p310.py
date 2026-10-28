# v310 = base (with D1S / V1S) + D1F (attn_kernel, decode1 full: one request, K = 14, C = 16, 2 KV heads, page 1, no
# sort, no RoPE) and V1F (attn8g3 full, verify1 full: one request, K = 15, 2 KV heads, page 1) compile-time instances.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)
# ---- attn_kernel D1F
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false>",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false>")
rep("""  const int Kp = D1S ? 1 : p.K;
  const int kc = D1S ? 0 : cid % p.K, rest = D1S ? cid : cid / p.K;
  const int hk1 = ONEH ? (D1S ? (rest & 1) : rest % p.Hkv) : 0;      // ONEH: the CTA's KV head
  const int grp = ONEH ? (hk1 >> 1) : rest % p.ngrp, b = ONEH ? (D1S ? (rest >> 1) : rest / p.Hkv) : rest / p.ngrp;
  const int row_bytes = (D1S ? 2 : p.Hkv) * 64;
  const int psh = D1S ? 0 : p.page_shift;
  const int rope = D1S ? 1 : p.rope;""", """  // D1F (decode1 full: one request, K = 14, C = 16, 2 KV heads, page 1, no sort, no RoPE): the same, constants folded
  const int Kp = D1S ? 1 : (D1F ? 14 : p.K);
  const int kc = D1S ? 0 : (D1F ? cid % 14 : cid % p.K), rest = D1S ? cid : (D1F ? cid / 14 : cid / p.K);
  const int hk1 = ONEH ? (D1S ? (rest & 1) : rest % p.Hkv) : 0;      // ONEH: the CTA's KV head
  const int grp = ONEH ? (hk1 >> 1) : (D1F ? 0 : rest % p.ngrp), b = ONEH ? (D1S ? (rest >> 1) : rest / p.Hkv) : (D1F ? rest : rest / p.ngrp);
  const int row_bytes = (D1S || D1F ? 2 : p.Hkv) * 64;
  const int psh = (D1S || D1F) ? 0 : p.page_shift;
  const int rope = D1S ? 1 : (D1F ? 0 : p.rope);""")
rep("  const bool srt = (L == 1) && p.window == 0 && p.sortn > 0 && !HS;",
    "  const bool srt = (L == 1) && p.window == 0 && p.sortn > 0 && !HS && !D1F;")
rep("""  if (pt_prefetch & 4194304) {   // one KV head per CTA (q_len 1 sliding windows, <= 2 tiles per CTA)""",
    """  if (l1st == 3 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0)   // decode1 full
    kern = tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>;
  if (pt_prefetch & 4194304) {   // one KV head per CTA (q_len 1 sliding windows, <= 2 tiles per CTA)""")
# ---- attn8g3 V1F
rep("template <bool FULL, bool V1S = false>", "template <bool FULL, bool V1S = false, bool V1F = false>")
rep("""  const int Kp = V1S ? 1 : p.K, Hkvp = V1S ? 2 : p.Hkv, psh = V1S ? 0 : p.page_shift, rope = V1S ? 1 : p.rope;
  const int kc = V1S ? 0 : cid % Kp, rest = V1S ? cid : cid / Kp, hkv = V1S ? (rest & 1) : rest % Hkvp, b = V1S ? (rest >> 1) : rest / Hkvp;""",
"""  // V1F (verify1 full: one request, K = 15, 2 KV heads, page 1, no RoPE)
  const int Kp = V1S ? 1 : (V1F ? 15 : p.K), Hkvp = (V1S || V1F) ? 2 : p.Hkv, psh = (V1S || V1F) ? 0 : p.page_shift,
            rope = V1S ? 1 : (V1F ? 0 : p.rope);
  const int kc = V1S ? 0 : (V1F ? cid % 15 : cid % Kp), rest = V1S ? cid : (V1F ? cid / 15 : cid / Kp);
  const int hkv = (V1S || V1F) ? (rest & 1) : rest % Hkvp, b = (V1S || V1F) ? (rest >> 1) : rest / Hkvp;""")
rep("""    if (window != 0 && B == 1 && K == 1 && Hkv == 2 && page_shift == 0 && rope) k3 = attn8g3_kernel<false, true>;   // verify1 sliding""",
    """    if (window != 0 && B == 1 && K == 1 && Hkv == 2 && page_shift == 0 && rope) k3 = attn8g3_kernel<false, true>;   // verify1 sliding
    if (window == 0 && B == 1 && K == 15 && Hkv == 2 && page_shift == 0) k3 = attn8g3_kernel<true, false, true>;   // verify1 full""")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
