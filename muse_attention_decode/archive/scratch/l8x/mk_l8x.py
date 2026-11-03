# TIMING-ONLY (wrong results): lean8s<67 + 8192> with ex2.approx.f16x2 replaced by an ALU-pipe stand-in (FFMA + F2I-free bit
# pattern: P' f16 bits = (x + 15) * 1024 via one FFMA per element + PRMT pack) -> upper bound of taking MUFU off the v1s path.
D = "/home/ubuntu/okc-work/muse_attention_decode/"
s = open(D + "sub_v561.py").read()
def rep1(t, old, new, n=1):
    c = t.count(old); assert c == n, (c, n, old[:100]); return t.replace(old, new)
n0 = s.index("lean8s_kernel(Params p) {")
n1 = s.index("__global__", n0 + 10)
k = s[n0:n1]
old = "lv_h2ex2(f16x2("
assert k.count(old) == 4, k.count(old)
k = k.replace("lv_h2ex2(f16x2(", "LX_EXP(f16x2(")
s = s[:n0] + k + s[n1:]
# the stand-in: (VAR & 8192) ? linear-interpolated 2^x from the f16 pair via integer math (HFMA2 + IMAD-like), else MUFU
macro = r'''
DEVI uint32_t lx_lin2(uint32_t xh) {   // f16x2 x (<= 0, log2 units) -> f16x2 bit patterns of 2^x, linear interpolation (ALU pipe)
  // bits = (x + 15) * 1024 per half: hfma2(x, 1024, 15360) evaluated in f16 is exact enough for timing purposes
  uint32_t y;
  asm("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(y) : "r"(xh), "r"(0x64006400u), "r"(0x73807380u));
  uint32_t lo, hi;
  asm("cvt.rzi.u16.f16 %0, %1;\n" : "=h"(*reinterpret_cast<unsigned short*>(&lo)) : "h"((unsigned short)(y & 0xffff)));
  asm("cvt.rzi.u16.f16 %0, %1;\n" : "=h"(*reinterpret_cast<unsigned short*>(&hi)) : "h"((unsigned short)(y >> 16)));
  return (lo & 0xffffu) | (hi << 16);
}
#define LX_EXP(x) ((VAR & 8192) ? lx_lin2(x) : lv_h2ex2(x))
'''
anchor = "template <int VAR>   // bit 0: two independent QK accumulators per n-tile; bit 1: fixed-reference key-quarter merge; bit 2: 16 warps; bit 6: bulk page-table prefetch"
s = rep1(s, anchor, macro + anchor)
s = rep1(s, "auto kern = var == 2115 ? lean8s_kernel<2115> :", "auto kern = var == 8259 ? lean8s_kernel<8259> : var == 2115 ? lean8s_kernel<2115> :")
s = rep1(s, "LEAN_V1S_VAR = 67 #", "LEAN_V1S_VAR = 8259 #")
s = rep1(s, '"muse_attn_v561"', '"muse_attn_l8x"')
open(D + "scratch/l8x/sub_l8x.py", "w").write(s)
print("ok", len(s))
