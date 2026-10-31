# p406 (on v405): fold more launch facts into the compile-time-C instances: FX = 1 batched sliding (K 1, 2 KV heads,
# page 1, RoPE), FX = 2 full hidden-sort (2 KV heads, page 1, no RoPE). Usage: p406.py in.py out.py module
import sys, re
src = open(sys.argv[1]).read()
src = re.sub(r'load_inline\("muse_attn_v\d+"', f'load_inline("{sys.argv[3]}"', src, count=1)
def rep(a, b, cnt=1):
    global src
    n = src.count(a); assert n == cnt, (n, a[:100]); src = src.replace(a, b)
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0>",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0>")
rep("""  const int Kp = D1S ? 1 : (D1F ? 14 : p.K);
  const int kc = D1S ? 0 : (D1F ? cid % 14 : cid % p.K), rest = D1S ? cid : (D1F ? cid / 14 : cid / p.K);
  const int hk1 = ONEH ? (D1S ? (rest & 1) : rest % p.Hkv) : 0;      // ONEH: the CTA's KV head
  const int grp = ONEH ? (hk1 >> 1) : (D1F ? 0 : rest % p.ngrp), b = ONEH ? (D1S ? (rest >> 1) : rest / p.Hkv) : (D1F ? rest : rest / p.ngrp);
  const int row_bytes = (D1S || D1F ? 2 : p.Hkv) * 64;
  const int psh = (D1S || D1F) ? 0 : p.page_shift;
  const int rope = D1S ? 1 : (D1F ? 0 : p.rope);""",
"""  // FX (fixed launch facts): 1 = batched sliding (K 1, 2 KV heads, page 1, RoPE), 2 = full (2 KV heads, page 1, no RoPE)
  const int Kp = (D1S || FX == 1) ? 1 : (D1F ? 14 : p.K);
  const int kc = (D1S || FX == 1) ? 0 : (D1F ? cid % 14 : cid % p.K), rest = (D1S || FX == 1) ? cid : (D1F ? cid / 14 : cid / p.K);
  const int hk1 = ONEH ? (D1S ? (rest & 1) : rest % p.Hkv) : 0;      // ONEH: the CTA's KV head
  const int grp = ONEH ? (hk1 >> 1) : ((D1F || FX) ? 0 : rest % p.ngrp), b = ONEH ? (D1S ? (rest >> 1) : rest / p.Hkv) : (D1F ? rest : (FX ? rest : rest / p.ngrp));
  const int row_bytes = (D1S || D1F || FX ? 2 : p.Hkv) * 64;
  const int psh = (D1S || D1F || FX) ? 0 : p.page_shift;
  const int rope = (D1S || FX == 1) ? 1 : ((D1F || FX == 2) ? 0 : p.rope);""")
rep("  if (l1st == STAGES && tcm && !(pt_prefetch & 4194304) && C == 8) kern = attn_kernel<1, STAGES, true, false, false, false, false, 8>;   // decode16 sliding\n  if (l1st == STAGES && tcm && !(pt_prefetch & 4194304) && C == 7) kern = attn_kernel<1, STAGES, true, false, false, false, false, 7>;   // decode32 sliding",
    """  const bool fx1 = window != 0 && K == 1 && Hkv == 2 && page_shift == 0 && rope, fx2 = window == 0 && Hkv == 2 && page_shift == 0 && !rope;
  if (l1st == STAGES && tcm && !(pt_prefetch & 4194304) && C == 8) kern = fx1 ? attn_kernel<1, STAGES, true, false, false, false, false, 8, 1> : attn_kernel<1, STAGES, true, false, false, false, false, 8>;   // decode16 sliding
  if (l1st == STAGES && tcm && !(pt_prefetch & 4194304) && C == 7) kern = fx1 ? attn_kernel<1, STAGES, true, false, false, false, false, 7, 1> : attn_kernel<1, STAGES, true, false, false, false, false, 7>;   // decode32 sliding""")
rep("    kern = tcm ? attn_kernel<1, 3, true, false, true> : (C == 2 ? attn_kernel<1, 3, false, false, true, false, false, 2> : attn_kernel<1, 3, false, false, true>);",
    "    kern = tcm ? attn_kernel<1, 3, true, false, true> : (C == 2 ? (fx2 ? attn_kernel<1, 3, false, false, true, false, false, 2, 2> : attn_kernel<1, 3, false, false, true, false, false, 2>) : attn_kernel<1, 3, false, false, true>);")
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2], len(src))
