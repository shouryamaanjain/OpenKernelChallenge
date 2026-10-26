"""v137 = v136 + the split for verify-1 (q_len 8, T = 8, the attn8g kernel: sliding, and the head-split full kernel):
attn8g gets the nogate path and the moved dependency wait (none at the start, one before the first exit)."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v136.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v137.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v137"
src = open(SRC).read()
OLDTAG = re.search(r'"muse_layer_(v\d+)_moe"', src).group(1)


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:140])
    return s.replace(old, new)


k0 = src.index("__global__ void __launch_bounds__(NTG, 1) attn8g_kernel(")
k1 = src.index("\n}\n", src.index("  if (s_flag[0] == 0) return;", k0))
kern = src[k0:k1]
kern = rep(kern, """    for (int k = u; k < nmine * 8; k += NTG - 128) {
      const int ri = k >> 3, c = k & 7, row = rank + C * ri;""", """    for (int k = u; k < (p.nogate ? 0 : nmine * 8); k += NTG - 128) {
      const int ri = k >> 3, c = k & 7, row = rank + C * ri;""")
kern = rep(kern, """    for (int k = tid - 128; k < nmine * 32; k += NTG - 128) {   // gates -> sigmoid (f16), off the tail
      const float2 gf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gs)[k]);""", """    for (int k = tid - 128; k < nmine * 32; k += NTG - 128) {   // gates -> sigmoid (f16), off the tail
      if (p.nogate) { reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(1.f, 1.f); continue; }
      const float2 gf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gs)[k]);""")
kern = rep(kern, """    asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel""",
           """    if (!p.nogate) asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel""")
kern = rep(kern, """  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(""", """  if (p.nogate) asm volatile("griddepcontrol.wait;" ::: "memory");   // complete only after the gate GEMV
  if (p.K == 1) return;
  __syncthreads();
  if (tid == 0) s_flag[0] = arrive_last(""")
src = src[:k0] + kern + src[k1:]
src = rep(src, "        qsplit = _QSPLIT and L == 1\n",
          "        qsplit = _QSPLIT and (L == 1 or (_QSPLIT8 and L == 8 and (bool(window) or headf)))   # attn8g has the nogate path\n")
src = rep(src, "_QGRID = int(", "_QSPLIT8 = int(os.environ.get(\"MUSE_QSPLIT8\", \"1\"))   # also q_len 8 on attn8g\n_QGRID = int(")
src = re.sub(r'"muse_layer_%s(_attn|_moe|_pj)?"' % OLDTAG, lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
