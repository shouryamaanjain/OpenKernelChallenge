# v511 = v499 + attn8ys GPD option (template; host bit 53, Python G3_WS_GP1): the gatherer's prologue gathers ONE tile (instead of
# GWPD = 3) before the CTA barrier that also holds the consumers (local timeline: the 3-tile prologue issue takes ~1 us after the
# entries land and every consumer waits for it at named_bar(1) / __syncthreads); tiles 1.. come from the main loop.
import sys
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v499.py").read()
YS0 = "__global__ void __launch_bounds__(512, 1) attn8ys_kernel(Params p, int chunk) {"
i0 = src.index(YS0); i1 = src.index("\n}\n", i0)
body = src[i0:i1]
n = body.count("GWPD")
assert n == 13, n
body = body.replace("GWPD", "GPD")
src = src[:i0] + body + src[i1:]
def rep(old, new, cnt=1):
    global src
    k = src.count(old); assert k == cnt, (k, old[:90])
    src = src.replace(old, new)
rep("template <int CC>   // cluster size\n__global__ void __launch_bounds__(512, 1) attn8ys_kernel",
    "template <int CC, int GPD = GWPD>   // cluster size; GPD: tiles gathered by the prologue (before the consumers' barrier)\n__global__ void __launch_bounds__(512, 1) attn8ys_kernel")
rep("""    auto ky = C == 3 ? attn8ys_kernel<3> : attn8ys_kernel<2>;""",
    """    const bool gp1 = (pt_prefetch >> 53) & 1;   // G3_WS_GP1
    auto ky = C == 3 ? (gp1 ? attn8ys_kernel<3, 1> : attn8ys_kernel<3>) : (gp1 ? attn8ys_kernel<2, 1> : attn8ys_kernel<2>);""")
rep("""                  | ((1 << 48) if (G3_WS and length == 8 and cfg["window"] and page == 1 and hkv == 2 and cfg["rope_theta"] and K == 1 and C in (2, 3)) else 0)""",
    """                  | ((1 << 48) if (G3_WS and length == 8 and cfg["window"] and page == 1 and hkv == 2 and cfg["rope_theta"] and K == 1 and C in (2, 3)) else 0)
                  | ((1 << 53) if (G3_WS_GP1 and length == 8 and cfg["window"]) else 0)""")
rep("""G3_WS = True            # verify16/32 sliding on attn8ys (128-key tiles, K = 1, C = 3 / 2; bit 48)""",
    """G3_WS = True            # verify16/32 sliding on attn8ys (128-key tiles, K = 1, C = 3 / 2; bit 48)
G3_WS_GP1 = False       # ... its gatherer's prologue gathers one tile, not three (bit 53)""")
rep('load_inline("muse_attn_v499"', 'load_inline("muse_attn_v511"')
open("/home/ubuntu/okc-work/muse_attention_decode/sub_v511.py", "w").write(src)
print("ok", len(src))
