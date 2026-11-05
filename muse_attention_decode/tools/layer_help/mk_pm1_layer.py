# Layer patch (attention session -> muse-decode-layer), on sub_final62c.py: PM1 = in-CTA pre-merge of the two same-head warp
# partials of the L = 1 sliding attn_kernel before the cluster DSMEM push (wpr 2 -> 1): warps 2 / 3 (tile 1, heads 0 / 1) hand
# their (o, m, l) to warps 0 / 1 (tile 0) through the free tile slot 2 (named barrier per head, the ONEH pattern), and only
# warps 0 / 1 push -> every owner receives C instead of 2C contributions (d1 s: 16 x 9 instead of 32 x 9 st.async per owner
# row) and sums half as many partials. Template flag PM1 (default false: existing instances unchanged), host bit 58, knob
# MUSE_A_PM1 (default 0 = today's path), d1 s only (B 1, L 1, window, not ONEH).
# usage: python3 mk_pm1_layer.py <in.py> <out.py>
import sys
s = open(sys.argv[1]).read()
n0 = len(s)


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (n, old[:140])
    s = s.replace(old, new)


rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool SP1 = false, int FB = 0>\n"
    "__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {\n",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool SP1 = false, int FB = 0, bool PM1 = false>\n"
    "__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {\n")
rep("constexpr int WPR = (L == 1) ? 2 : 1;\n", "constexpr int WPR = (L == 1) ? ((PM1 && !ONEH) ? 1 : 2) : 1;\n")
# pre-merge block, right before the cluster wait that precedes the pushes (after the ONEH merge block)
anchor = "cluster_wait();\nconst uint32_t rx_base = smem_u32(RX), bar_base = smem_u32(rxbar);\nauto push = [&](int row, int slot, const float* o16, int off, int nf4, float m, float l, bool ml) {\n"
pm = """if constexpr (PM1 && !ONEH && L == 1) {
if (!(p.window != 0 && STAGES >= 3 && ntiles <= 2)) __syncthreads();
float* cb = reinterpret_cast<float*>(tiles + 2 * TILE * 256) + (h * 32 + lane) * 20;
if (warp >> 1) {
#pragma unroll
for (int dm = 0; dm < 4; dm++) *reinterpret_cast<float4*>(cb + 4 * dm) = make_float4(a1.o[dm][0], a1.o[dm][1], a1.o[dm][2], a1.o[dm][3]);
*reinterpret_cast<float4*>(cb + 16) = make_float4(a1.m[0], a1.m[1], a1.l[0], a1.l[1]);
}
named_bar(1 + h, 64);
if (!(warp >> 1)) {
const float4 ml = *reinterpret_cast<const float4*>(cb + 16);
const float mb[2] = {ml.x, ml.y}, lb[2] = {ml.z, ml.w};
float wa[2], wb[2];
#pragma unroll
for (int c = 0; c < 2; c++) {
const float mn = fmaxf(a1.m[c], mb[c]);
wa[c] = (a1.m[c] == -INFINITY) ? 0.f : ex2(a1.m[c] - mn);
wb[c] = (mb[c] == -INFINITY) ? 0.f : ex2(mb[c] - mn);
a1.m[c] = mn;
a1.l[c] = a1.l[c] * wa[c] + lb[c] * wb[c];
}
#pragma unroll
for (int dm = 0; dm < 4; dm++) {
const float4 ob = *reinterpret_cast<const float4*>(cb + 4 * dm);
a1.o[dm][0] = a1.o[dm][0] * wa[0] + ob.x * wb[0];
a1.o[dm][1] = a1.o[dm][1] * wa[1] + ob.y * wb[1];
a1.o[dm][2] = a1.o[dm][2] * wa[0] + ob.z * wb[0];
a1.o[dm][3] = a1.o[dm][3] * wa[1] + ob.w * wb[1];
}
}
}
"""
rep(anchor, pm + anchor)
# pushes: with PM1 only warps 0 / 1 push, into slot = rank
rep("if (!ONEH || !(warp & 1))\n#pragma unroll\nfor (int c = 0; c < 2; c++) {\nfloat l = a1.l[c];\n",
    "if ((!ONEH || !(warp & 1)) && (!(PM1 && !ONEH) || !(warp >> 1)))\n#pragma unroll\nfor (int c = 0; c < 2; c++) {\nfloat l = a1.l[c];\n")
rep("const uint32_t dst = map_rank(rx_base + (((rank * 2 + (warp >> 1)) * nmine_max + ri) * PSTR_H1) * 4, d);\n",
    "const uint32_t dst = map_rank(rx_base + ((((PM1 && !ONEH) ? rank : rank * 2 + (warp >> 1)) * nmine_max + ri) * PSTR_H1) * 4, d);\n")
# host: bit 58 picks the PM1 twins of the generic L = 1 tcm instances (d1 s)
rep("auto kern = l1st == 3 ? (tcm ? attn_kernel<1, 3, true> : attn_kernel<1, 3, false>) : (tcm ? attn_kernel<1, STAGES, true> : attn_kernel<1, STAGES, false>);\n",
    "auto kern = l1st == 3 ? (tcm ? attn_kernel<1, 3, true> : attn_kernel<1, 3, false>) : (tcm ? attn_kernel<1, STAGES, true> : attn_kernel<1, STAGES, false>);\n"
    "if (((pt_prefetch >> 58) & 1) && tcm && window != 0 && !(pt_prefetch & 4194304))\n"
    "kern = l1st == 3 ? attn_kernel<1, 3, true, false, false, false, false, 0, 0, false, 0, true> : attn_kernel<1, STAGES, true, false, false, false, false, 0, 0, false, 0, true>;\n")
rep('_A_FXS = int(os.environ.get("MUSE_A_FXS", "4"))\n',
    '_A_FXS = int(os.environ.get("MUSE_A_FXS", "4"))\n_A_PM1 = int(os.environ.get("MUSE_A_PM1", "0"))\n')
rep("                         | ((1 << 57) if (_A_HSDT and hs_ok and _A_HSORT and L == 1 and not window) else 0) | lce, cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])",
    "                         | ((1 << 58) if (_A_PM1 and L == 1 and window and B == 1 and not oneh) else 0)\n"
    "                         | ((1 << 57) if (_A_HSDT and hs_ok and _A_HSORT and L == 1 and not window) else 0) | lce, cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])")

# ---- size: drop production-dead ONEH code in attn_kernel (62c instantiates no ONEH kernel: its dispatch block and host path
# are gone) -- the post-loop ONEH pair merge and the ONEH branch of patch_new
o0 = s.index("if (ONEH) {\nif (!(L == 1 && p.window != 0 && STAGES >= 3 && ntiles <= 2)) __syncthreads();\n")
o1 = s.index("if constexpr (PM1 && !ONEH && L == 1) {\n", o0)
assert o1 - o0 < 2000, o1 - o0
s = s[:o0] + s[o1:]
p0 = s.index("if (ONEH) {\n#pragma unroll\nfor (int k = 0; k < 2; k++) {\nconst int tk = ftk1 + 32 * k, pos = p0 + tl * TILE + tk;\n")
p1 = s.index("continue;\n}\n", p0) + len("continue;\n}\n")
assert p1 - p0 < 800, p1 - p0
s = s[:p0] + s[p1:]
s = s.replace('_ATTN_NAME = "muse_layer_v375_attn_fxs3"', '_ATTN_NAME = "muse_layer_v375_attn_pm1"', 1)
open(sys.argv[2], "w").write(s)
print("wrote", sys.argv[2], len(s), "bytes (delta", len(s) - n0, ")")
