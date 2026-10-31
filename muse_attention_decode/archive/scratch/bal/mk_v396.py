# sub_v396.py = v395 + attn8r (direct warpgroup epilogue) for the attn8q batches (flag bit 28)
import sys
src = open("sub_v395.py").read()
kern = open("scratch/bal/attn8r.cu").read()
out = sys.argv[1] if len(sys.argv) > 1 else "sub_v396.py"
mod = sys.argv[2] if len(sys.argv) > 2 else "muse_attn_v396"
def rep(a, b, cnt=1):
    global src
    n = src.count(a); assert n == cnt, (n, a[:100]); src = src.replace(a, b)
rep('load_inline("muse_attn_v395"', f'load_inline("{mod}"')
anchor = "// ---------------------------------------------------------------- q_len 8, one KV head per CTA\n// For sliding windows"
rep(anchor, kern + "\n\n" + anchor)
rep("""      auto kq = (pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>;""",
    """      auto kq = (pt_prefetch & 131072) ? attn8q_kernel<112> : attn8q_kernel<104>;
      if ((pt_prefetch & 268435456) && K > 1) kq = (pt_prefetch & 131072) ? attn8r_kernel<112> : attn8r_kernel<104>;   // direct epilogue""")
rep("G3_BATCHES = (1, 16, 32)\n", "G3_BATCHES = (1, 16, 32)\nDIRECT8Q = True          # attn8q batches: direct warpgroup epilogue (attn8r)\n")
rep("""                  | (4194304 if oneh else 0),""",
    """                  | (4194304 if oneh else 0)
                  | (268435456 if (DIRECT8Q and length == 8 and not cfg["window"] and batch in SPLITPROD_BATCHES) else 0),""")
open(out, "w").write(src)
print("wrote", out)
