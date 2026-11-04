# Port the attention problem's current decode-sliding FX path (FX constants + L1_SPEC (SP1) + 3-stage ring, optional delayed
# second tile FB == 2) into a copy of the layer file, gated by MUSE_A_FXS (0 = off = A7 as before; 1 = FX path for L == 1 sliding
# at B in (16, 32); 2 = + delayed second tile). All existing instances keep their code (new template params default off).
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(a, b, n=1):
    global s
    c = s.count(a)
    assert c == n, (a[:120], c)
    s = s.replace(a, b)
# 1. tile_l1: SP1 (speculative reference) + two QK accumulators, both only when SP1
rep("template <int NM = 2>\nDEVI void tile_l1(", "template <int NM = 2, bool SP1 = false>\nDEVI void tile_l1(")
rep("""s[mi][0] = s[mi][1] = s[mi][2] = s[mi][3] = 0.f;
#pragma unroll
for (int r = 0; r < 4; r++) {
uint32_t a0, a1, a2, a3;
fp8x4_to_f16(xa[r], a0, a2);
fp8x4_to_f16(xb[r], a1, a3);
hmma(s[mi], a0, a1, a2, a3, qb[r][0], qb[r][1]);
}
}""", """float s2[4] = {0.f, 0.f, 0.f, 0.f};
s[mi][0] = s[mi][1] = s[mi][2] = s[mi][3] = 0.f;
#pragma unroll
for (int r = 0; r < 4; r++) {
uint32_t a0, a1, a2, a3;
fp8x4_to_f16(xa[r], a0, a2);
fp8x4_to_f16(xb[r], a1, a3);
hmma((!SP1 || r < 2) ? s[mi] : s2, a0, a1, a2, a3, qb[r][0], qb[r][1]);
}
if constexpr (SP1) {
#pragma unroll
for (int e = 0; e < 4; e++) s[mi][e] += s2[e];
}
}""")
rep("""for (int mi = 2; mi < NM; mi++) mx = fmaxf(mx, fmaxf(s[mi][c], s[mi][c + 2]));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
mn[c] = fmaxf(A.m[c], mx * cs);
grow |= mn[c] > A.m[c];
}
if (__any_sync(0xffffffffu, grow)) {
#pragma unroll
for (int c = 0; c < 2; c++) {
const float alpha""", """for (int mi = 2; mi < NM; mi++) mx = fmaxf(mx, fmaxf(s[mi][c], s[mi][c + 2]));
if constexpr (SP1) {
mn[c] = mx;
grow |= !(mx * cs <= A.m[c] + 6.f);
} else {
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
mn[c] = fmaxf(A.m[c], mx * cs);
grow |= mn[c] > A.m[c];
}
}
if (__any_sync(0xffffffffu, grow)) {
if constexpr (SP1) {
#pragma unroll
for (int c = 0; c < 2; c++) {
float mx = mn[c];
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
mn[c] = fmaxf(A.m[c], mx * cs);
}
}
#pragma unroll
for (int c = 0; c < 2; c++) {
const float alpha""")
# 2. attn_kernel template + FX constant folding
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0>\n__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool SP1 = false, int FB = 0>\n__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(")
rep("const int Kp = D1S ? 1 : (D1F ? 14 : p.K);\nconst int kc = D1S ? 0 : (D1F ? cid % 14 : cid % p.K), rest = D1S ? cid : (D1F ? cid / 14 : cid / p.K);",
    "const int Kp = (D1S || FX == 1) ? 1 : (D1F ? 14 : p.K);\nconst int kc = (D1S || FX == 1) ? 0 : (D1F ? cid % 14 : cid % p.K), rest = (D1S || FX == 1) ? cid : (D1F ? cid / 14 : cid / p.K);")
rep("const int grp = ONEH ? (hk1 >> 1) : (D1F ? 0 : rest % p.ngrp), b = ONEH ? (D1S ? (rest >> 1) : rest / p.Hkv) : (D1F ? rest : rest / p.ngrp);\nconst int row_bytes = (D1S || D1F ? 2 : p.Hkv) * 64;\nconst int psh = (D1S || D1F) ? 0 : p.page_shift;\nconst int rope = D1S ? 1 : (D1F ? 0 : p.rope);",
    "const int grp = ONEH ? (hk1 >> 1) : ((D1F || FX) ? 0 : rest % p.ngrp), b = ONEH ? (D1S ? (rest >> 1) : rest / p.Hkv) : (D1F ? rest : (FX ? rest : rest / p.ngrp));\nconst int row_bytes = (D1S || D1F || FX ? 2 : p.Hkv) * 64;\nconst int psh = (D1S || D1F || FX) ? 0 : p.page_shift;\nconst int rope = (D1S || FX == 1) ? 1 : ((D1F || FX == 2) ? 0 : p.rope);")
# 3. delayed second tile (FB == 2)
rep("for (int tl = 0; tl < (D1S ? 2 : STAGES - 1); tl++) { issue_gather(tl, false); cp_commit(); }",
    "for (int tl = 0; tl < (D1S ? 2 : (FB ? 1 : STAGES - 1)); tl++) { issue_gather(tl, false); cp_commit(); }")
rep("csync();\nif (has_new) patch_new();\nAcc1 a1;",
    "if constexpr (FB == 2) { for (int tl = 1; tl < STAGES - 1; tl++) { issue_gather(tl, false); cp_commit(); } }\ncsync();\nif (has_new) patch_new();\nAcc1 a1;")
# 4. SP1 in the main loop's tile call
rep("if (!ONEH || warp < 2) tile_l1(tile, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (ONEH ? warp : warp >> 1), g, t);",
    "if (!ONEH || warp < 2) tile_l1<2, SP1>(tile, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (ONEH ? warp : warp >> 1), g, t);")
# 5. host dispatch: bit 46 = FX path (C 8 / C 7, 3 stages, TCM, SP1), bit 47 = delayed second tile
rep("kern = tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>;\nif (pt_prefetch & 4194304) {",
    "kern = tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>;\n"
    "if (((pt_prefetch >> 46) & 1) && l1st == 3 && window != 0 && tcm && !(pt_prefetch & 4194304) && K == 1 && Hkv == 2 && page_shift == 0 && rope && (C == 8 || C == 7))\n"
    "kern = C == 8 ? (((pt_prefetch >> 47) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 8, 1, true, 2> : attn_kernel<1, 3, true, false, false, false, false, 8, 1, true>)\n"
    ": (((pt_prefetch >> 47) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 7, 1, true, 2> : attn_kernel<1, 3, true, false, false, false, false, 7, 1, true>);\n"
    "if (pt_prefetch & 4194304) {")
# 6. Python: knob, routing away from A7, split, flags
rep('_A_SLIDE_ST3 = tuple(int(v) for v in os.environ.get("MUSE_A_SLIDE_ST3", "").split(",") if v)',
    '_A_SLIDE_ST3 = tuple(int(v) for v in os.environ.get("MUSE_A_SLIDE_ST3", "").split(",") if v)\n'
    '_A_FXS = int(os.environ.get("MUSE_A_FXS", "0"))   # attention FX path for L == 1 sliding at B 16 / 32 (C 8 / 7, 3 stages, SP1); 2: + delayed tile')
rep("    occ8, headf, oneh = 0, False, False\n    if L == 8 and window and B in _A_SLIDE8_C and _A_SPLIT is None:",
    "    occ8, headf, oneh = 0, False, False\n"
    "    fxs = bool(_A_FXS and L == 1 and window and B in (16, 32) and ps == 1 and cfg[\"rope_theta\"] and cfg[\"num_kv_heads\"] == 2)\n"
    "    if fxs:\n        Ka, Ca = 1, (8 if B == 16 else 7)\n"
    "    elif L == 8 and window and B in _A_SLIDE8_C and _A_SPLIT is None:")
rep("    elif _A7 and L == 1 and (_A7 & (1 if window else 2)) and (_A7_MINB <= B or not window) and B <= 512 and not hs_ok:",
    "    elif _A7 and L == 1 and (_A7 & (1 if window else 2)) and (_A7_MINB <= B or not window) and B <= 512 and not hs_ok and not fxs:")
rep("                         | (4194304 if oneh else 0) | lce, cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])",
    "                         | (((1024 | (1 << 46) | ((1 << 47) if _A_FXS == 2 else 0)) if fxs else 0))\n"
    "                         | (4194304 if oneh else 0) | lce, cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])")
open(out, "w").write(s)
print("wrote", out, len(s), "delta", len(s) - len(open(src).read()))
