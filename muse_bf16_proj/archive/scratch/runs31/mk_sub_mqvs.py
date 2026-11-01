# mq VS (ABL 4096 with ESC 256): escapes as one correction mma each AFTER the k-block's main mma (pair (w, -v) in the owning
# lane's A register, the lanes of the escape's k column put their own x value duplicated in the matching B register),
# instead of patching the decoded A registers between decode and mma (that patch serializes decode -> patch -> mma on every
# k-block: mq's escape-free twin is 0.42 us faster even on the DRAM-bound H100). Records / layout unchanged.
# usage: python3 mk_sub_mqvs.py <in_sub> <out_sub> <module>
import ast, re, sys
inp, outp, mod = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(inp).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:90])
    s = s.replace(old, new)
rep("  static constexpr bool ESC = ABL & 256;\n",
    "  static constexpr bool ESC = ABL & 256;\n"
    "  static constexpr bool VSM = (ABL & 4096) && (ABL & 256);   // VS: escapes as correction mma after the main mma\n")
rep("      while ((rnext >> 24) == (uint32_t)it) {   // uniform; rare: patch this k-block's escaped high bytes\n",
    "      while (!CF::VSM && (rnext >> 24) == (uint32_t)it) {   // uniform; rare: patch this k-block's escaped high bytes\n")
old = """          if (ABL & 1) acc[r][i][0] += __int_as_float((a[st][r][0] ^ a[st][r][3] ^ b0 ^ b1) & 0x3f00ffffu);
          else mma16816(acc[r][i], a[st][r], b0, b1);
        }
      }
    }
"""
new = """          if (ABL & 1) acc[r][i][0] += __int_as_float((a[st][r][0] ^ a[st][r][3] ^ b0 ^ b1) & 0x3f00ffffu);
          else mma16816(acc[r][i], a[st][r], b0, b1);
        }
      }
    }
    if constexpr (CF::VSM) {   // this k-block's escapes: one exact correction mma each (w x - v x, fused)
      static_assert(!CF::MINI, "VSM: no MINI rows");
      while ((rnext >> 24) == (uint32_t)it) {
        const uint32_t idx = (rnext >> 16) & 31u, L = (rnext >> 8) & 31u, hf = (rnext >> 13) & 1u;
        const int q_ = (int)(idx & 3u), r_ = (int)((idx >> 2) & 1u), st_ = (int)(idx >> 3);
        uint32_t dv = 0u;
        switch (idx) {
#define MQ_PV(I) case I: dv = a[(I) >> 3][((I) >> 2) & 1][(I) & 3]; break;
          MQ_PV(0) MQ_PV(1) MQ_PV(2) MQ_PV(3) MQ_PV(4) MQ_PV(5) MQ_PV(6) MQ_PV(7)
          MQ_PV(8) MQ_PV(9) MQ_PV(10) MQ_PV(11) MQ_PV(12) MQ_PV(13) MQ_PV(14) MQ_PV(15)
          MQ_PV(16) MQ_PV(17) MQ_PV(18) MQ_PV(19) MQ_PV(20) MQ_PV(21) MQ_PV(22) MQ_PV(23)
          MQ_PV(24) MQ_PV(25) MQ_PV(26) MQ_PV(27) MQ_PV(28) MQ_PV(29) MQ_PV(30) MQ_PV(31)
#undef MQ_PV
        }
        const uint32_t v = hf ? (dv >> 16) : (dv & 0xFFFFu);          // decoded value (lane L)
        const uint32_t w = ((rnext & 0xFFu) << 8) | (v & 0xFFu);       // true value: true high byte, same low byte
        const uint32_t pr = w | ((v ^ 0x8000u) << 16);                 // (w, -v) as bf16x2
        uint32_t A[4];
#pragma unroll
        for (int q = 0; q < 4; q++) A[q] = (lane == (int)L && q == q_) ? pr : 0u;
        const bool bl = (lane & 3) == (int)(L & 3u), hi = q_ >= 2;
#pragma unroll
        for (int i = 0; i < MT; i++) {
          const uint4 xa = (st_ & 2) ? xv[i][1] : xv[i][0];           // B words of step st_ (literal indices)
          const uint32_t bl0 = (st_ & 1) ? xa.z : xa.x, bl1 = (st_ & 1) ? xa.w : xa.y;
          const uint32_t bs = hi ? bl1 : bl0;
          const uint32_t xh = hf ? (bs >> 16) : (bs & 0xFFFFu);
          const uint32_t bd = bl ? (xh | (xh << 16)) : 0u;
          if (r_ == 0) mma16816(acc[0][i], A, hi ? 0u : bd, hi ? bd : 0u);
          else mma16816(acc[1][i], A, hi ? 0u : bd, hi ? bd : 0u);
        }
        eidx++;
        rnext = eidx < CF::MAXR ? __shfl_sync(0xffffffffu, recv, eidx & 31) : 0xFFFFFFFFu;
      }
    }
"""
rep(old, new)
xs = ["X(4, 1, 8, 2, 8, 1, 4352, 1)", "X(4, 1, 8, 4, 6, 1, 4352, 1)", "X(2, 2, 6, 2, 6, 1, 4352, 1)"]
i = s.index("#define MQ_LIST(X) "); j = s.index("\n", i)
s = s[:j] + " " + " ".join(x for x in xs if x not in s[i:j]) + s[j:]
add = {('pooler', 32): [('mq', 4, 1, 8, 2, 8, 1, 4352), ('mq', 4, 1, 8, 4, 6, 1, 4352)], ('unpooler', 16): [('mq', 2, 2, 6, 2, 6, 1, 4352)]}
k = s.index("\nCANDS = {"); e = s.index("\n}\n", k)
cd = ast.literal_eval(s[k + len("\nCANDS = "):e + 2])
for kk, v in add.items():
    cd[kk] = list(cd[kk]) + [c for c in v if c not in cd[kk]]
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
s = s[:k + 1] + "\n".join(lines) + s[e + 2:]
s, n = re.subn(r'load_inline\("muse_proj_(\w+)"', f'load_inline("muse_proj_{mod}"', s, count=1)
assert n == 1
open(outp, 'w').write(s)
print(len(s))
