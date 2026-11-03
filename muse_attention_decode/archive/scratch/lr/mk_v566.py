# v566 = v565 + attn8g3 template params PD3 (prologue tiles, default G3PD = 4) and FL3 (tiles in flight, 0 = default G3FL 4 /
# G3FL_F 18); G3_DEEP (host bit 32) selects LR instances with PD3 = 6 (+ FL3 = 6 on sliding FX) for v32s / v1f.
D = "/home/ubuntu/okc-work/muse_attention_decode/"
s = open(D + "sub_v565.py").read()
def rep1(t, old, new, n=1):
    c = t.count(old); assert c == n, (c, n, old[:100]); return t.replace(old, new)
g0 = s.index("template <bool FULL, bool V1S = false, bool V1F = false, int CC = 0, bool FX = false, bool PG = false, bool E2G = false, bool PM3 = false, bool F1 = false, bool LR = false, bool SP = false, bool DC = false>")
g1 = s.index("template <int GSW_, int IDXN, bool ER = false", g0)
g = s[g0:g1]
g = rep1(g, "bool LR = false, bool SP = false, bool DC = false>", "bool LR = false, bool SP = false, bool DC = false, int PD3 = G3PD, int FL3 = 0>")
n_pd = g.count("G3PD")
g = g.replace("G3PD", "PD3").replace("int PD3 = PD3", "int PD3 = G3PD")
g = rep1(g, "constexpr int FLX = FULL ? G3FL_F : G3FL;", "constexpr int FLX = FL3 ? FL3 : (FULL ? G3FL_F : G3FL);")
s = s[:g0] + g + s[g1:]
print("G3PD uses replaced:", n_pd)
s = rep1(s, "    const bool g3dc = (pt_prefetch >> 49) & 1;   // G3_DC: dynamic tile claims\n",
            "    const bool g3dc = (pt_prefetch >> 49) & 1;   // G3_DC: dynamic tile claims\n    const bool g3deep = (pt_prefetch >> 32) & 1;   // G3_DEEP: 6 prologue tiles (+ 6 in flight on sliding)\n")
for c in ("3", "2"):
    old = f": attn8g3_kernel<false, false, false, {c}, true, false, false, false, false, true>)"
    new = f": (g3deep ? attn8g3_kernel<false, false, false, {c}, true, false, false, false, false, true, false, false, 6, 6> : attn8g3_kernel<false, false, false, {c}, true, false, false, false, false, true>))"
    s = rep1(s, old, new)
old = ": attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true>)"
new = ": (g3deep ? attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true, false, false, 6, 0> : attn8g3_kernel<true, false, true, 0, false, false, false, false, false, true>))"
s = rep1(s, old, new)
s = rep1(s, "YS_DC = False            # attn8ys dynamic tile claims (bit 33; no LR / SP)\n",
            "YS_DC = False            # attn8ys dynamic tile claims (bit 33; no LR / SP)\n"
            "G3_DEEP = False          # attn8g3 LR instances with 6 prologue tiles (+ 6 in flight on sliding FX) (bit 32) for G3_DEEP_SHAPES\n"
            "G3_DEEP_SHAPES = ((1, 0), (16, 1), (32, 1))\n")
s = rep1(s, "                  | ((1 << 33) if (YS_DC and length == 8 and cfg[\"window\"]) else 0)\n",
            "                  | ((1 << 33) if (YS_DC and length == 8 and cfg[\"window\"]) else 0)\n"
            "                  | ((1 << 32) if (G3_DEEP and length == 8 and (cfg[\"window\"] or headf) and G3 and (batch, 1 if cfg[\"window\"] else 0) in G3_DEEP_SHAPES) else 0)\n")
s = rep1(s, '"muse_attn_v565"', '"muse_attn_v566"')
open(D + "sub_v566.py", "w").write(s)
print("ok", len(s))
