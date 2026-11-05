"""D1_SSPR=R: D1K keeps R replicas of the per-W2-m-tile sums of squares (ssp) and each combining CTA polls its own one.

Placement labs (tools/mkd1ord*.py, Nov 3): identical D1K modules run ~1.8% slower or faster depending only on WHERE
their ssp buffer (16 KB: [2 parities][8 routes][256 m-tiles] floats) was allocated. Every combining CTA (b < 128)
sentinel-polls all 256 values of every route (8 lines per route) each round, so ~128 SMs hammer the same few L2 lines;
how those lines hash onto L2 slices sets the poll latency. With D1_SSPR=R the reducer's lanes 0..R-1 store the
m-tile's value into R replicas (4096 floats apart, one predicated store), every combine reads replica b % R (128 / R
pollers per line, R placements averaged), and the other parity's reset covers all replicas. -DD1_SSPR=R (R <= 16;
default 1 = as before). The host allocates R x 4096 floats for ssp (_d1k_state). Hybrid file (_D1K_CUDA + _d1k_state)
or dev/d1k.py (D1K_CUDA + make_state).
usage: python tools/patch_d1sspr.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
key = '_D1K_CUDA = r"""' if '_D1K_CUDA = r"""' in full else 'D1K_CUDA = r"""'
_a = full.index(key) + len(key)
_b = full.index('"""', _a)
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("constexpr int NCW = 8;\n#endif", "constexpr int NCW = 8;\n#endif\n#ifndef D1_SSPR\n#define D1_SSPR 1  // tools/patch_d1sspr.py: ssp replicas (combine CTA b polls replica b % D1_SSPR)\n#endif\nstatic_assert(D1_SSPR >= 1 && D1_SSPR <= 16, \"D1_SSPR\");")
# reducer: one predicated store per replica lane
rep("        if (lane == 0) p.ssp[(size_t)(par * 8 + sl) * 256 + mt] = u;",
    "        if (lane < D1_SSPR) p.ssp[(size_t)lane * 4096 + (size_t)(par * 8 + sl) * 256 + mt] = u;  // (lanes 0-15 hold the sum)")
# the other parity's reset: every replica
rep("""      uint4* sp = reinterpret_cast<uint4*>(p.ssp + (size_t)((par ^ 1) * 8) * 256);
      for (int u = b * 32 + lane; u < 8 * 256 / 4; u += G * 32) sp[u] = sv;""",
    """      for (int u = b * 32 + lane; u < D1_SSPR * (8 * 256 / 4); u += G * 32)
        reinterpret_cast<uint4*>(p.ssp + (size_t)(u / 512) * 4096 + (size_t)((par ^ 1) * 8) * 256)[u % 512] = sv;""")
# the combines read their replica
rep("d1k_combine(p.zbuf, p.ssp, p.out, M.slot, M.tw, reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF), E, par, true, b);",
    "d1k_combine(p.zbuf, p.ssp + (size_t)(b % D1_SSPR) * 4096, p.out, M.slot, M.tw, reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF), E, par, true, b);")
rep("d1k_combine(p.zbuf, p.ssp, p.out, M.slot, M.tw, reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF), E, par, false, cb,",
    "d1k_combine(p.zbuf, p.ssp + (size_t)(cb % D1_SSPR) * 4096, p.out, M.slot, M.tw, reinterpret_cast<const __nv_bfloat16*>(smem + PW_OFF), E, par, false, cb,")
out = full[:_a] + src + full[_b:]
# host: room for 16 replicas (the largest R), whatever R the module was built with
old_h = '"ssp": torch.full((2 * 8 * 256,), -1, dtype=torch.int32, device=device).view(torch.float32),'
if old_h in out:
    out = out.replace(old_h, '"ssp": torch.full((16 * 2 * 8 * 256,), -1, dtype=torch.int32, device=device).view(torch.float32),  # (D1_SSPR <= 16 replicas)')
else:
    print("note: ssp allocation not found (dev file?)")
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
