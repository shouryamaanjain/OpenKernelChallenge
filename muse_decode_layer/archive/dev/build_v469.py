"""v469 FX: the attention session's decode-sliding path for batch 16 / 32 (their attn_kernel FX = 1 'fixed launch facts':
K 1, 2 KV heads, page 1, RoPE; clusters of 8 (b16) / 7 (b32); 3-stage tile ring (bit 10); SP1 speculative reference in
tile_l1 (bit 50)) instead of A7 at d16s / d32s. Ports: tile_l1 SP1 + the two-accumulator QK chain (their v576), the FX
launch-fact block (their v467), attn_kernel template params FX / SP1, host instances (their sub_v576 lines ~9951-9952,
FB variants dropped). Knob _A_FX (default 0). usage: python dev/build_v469.py in.py out.py"""
import sys
src_f, out_f = sys.argv[1:3]
s = open(src_f).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


# tile_l1: SP1 + two-accumulator QK chain
rep("""template <int NM = 2>
DEVI void tile_l1(const uint8_t* tile, int pos0, int v0, int v1, bool need_mask, const uint32_t (&qb)[4][2],""",
    """template <int NM = 2, bool SP1 = false>
DEVI void tile_l1(const uint8_t* tile, int pos0, int v0, int v1, bool need_mask, const uint32_t (&qb)[4][2],""")
a = s.index("DEVI void tile_l1(const uint8_t* tile")
b = s.index("\nDEVI", a + 10) if "\nDEVI" in s[a + 10:a + 6000] else a + 6000
body = s[a:b]
o1 = """s[mi][0] = s[mi][1] = s[mi][2] = s[mi][3] = 0.f;
#pragma unroll
for (int r = 0; r < 4; r++) {
uint32_t a0, a1, a2, a3;
fp8x4_to_f16(xa[r], a0, a2);
fp8x4_to_f16(xb[r], a1, a3);
hmma(s[mi], a0, a1, a2, a3, qb[r][0], qb[r][1]);
}"""
n1 = """s[mi][0] = s[mi][1] = s[mi][2] = s[mi][3] = 0.f;
float s2[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
for (int r = 0; r < 4; r++) {
uint32_t a0, a1, a2, a3;
fp8x4_to_f16(xa[r], a0, a2);
fp8x4_to_f16(xb[r], a1, a3);
hmma(r < 2 ? s[mi] : s2, a0, a1, a2, a3, qb[r][0], qb[r][1]);
}
#pragma unroll
for (int e = 0; e < 4; e++) s[mi][e] += s2[e];"""
assert body.count(o1) == 1, body.count(o1)
body = body.replace(o1, n1)
o2 = """for (int mi = 2; mi < NM; mi++) mx = fmaxf(mx, fmaxf(s[mi][c], s[mi][c + 2]));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 4));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 8));
mx = fmaxf(mx, __shfl_xor_sync(0xffffffffu, mx, 16));
mn[c] = fmaxf(A.m[c], mx * cs);
grow |= mn[c] > A.m[c];
}
if (__any_sync(0xffffffffu, grow)) {"""
n2 = """for (int mi = 2; mi < NM; mi++) mx = fmaxf(mx, fmaxf(s[mi][c], s[mi][c + 2]));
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
}"""
assert body.count(o2) == 1, body.count(o2)
body = body.replace(o2, n2)
s = s[:a] + body + s[b:]
# attn_kernel: FX / SP1 template params, launch facts, the tile_l1 call
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0>\n__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool SP1 = false>\n__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {")
rep("const int Kp = D1S ? 1 : (D1F ? 14 : p.K);\nconst int kc = D1S ? 0 : (D1F ? cid % 14 : cid % p.K), rest = D1S ? cid : (D1F ? cid / 14 : cid / p.K);",
    "const int Kp = (D1S || FX == 1) ? 1 : (D1F ? 14 : p.K);\nconst int kc = (D1S || FX == 1) ? 0 : (D1F ? cid % 14 : cid % p.K), rest = (D1S || FX == 1) ? cid : (D1F ? cid / 14 : cid / p.K);")
rep("const int grp = ONEH ? (hk1 >> 1) : (D1F ? 0 : rest % p.ngrp), b = ONEH ? (D1S ? (rest >> 1) : rest / p.Hkv) : (D1F ? rest : rest / p.ngrp);\nconst int row_bytes = (D1S || D1F ? 2 : p.Hkv) * 64;\nconst int psh = (D1S || D1F) ? 0 : p.page_shift;\nconst int rope = D1S ? 1 : (D1F ? 0 : p.rope);",
    "const int grp = ONEH ? (hk1 >> 1) : ((D1F || FX) ? 0 : rest % p.ngrp), b = ONEH ? (D1S ? (rest >> 1) : rest / p.Hkv) : (D1F ? rest : (FX ? rest : rest / p.ngrp));\nconst int row_bytes = (D1S || D1F || FX ? 2 : p.Hkv) * 64;\nconst int psh = (D1S || D1F || FX) ? 0 : p.page_shift;\nconst int rope = (D1S || FX == 1) ? 1 : ((D1F || FX == 2) ? 0 : p.rope);")
rep("if (!ONEH || warp < 2) tile_l1(tile, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (ONEH ? warp : warp >> 1), g, t);",
    "if (!ONEH || warp < 2) tile_l1<2, SP1>(tile, pos0, p0, p1, need_mask, qb, a1, cs, h, 32 * (ONEH ? warp : warp >> 1), g, t);")
# host instances (decode sliding, K 1, 2 KV heads, page 1, RoPE, 3 stages, clusters of 8 / 7)
rep("""if (l1st == 3 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0)
kern = tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>;""",
    """if (l1st == 3 && p.sortn == 0 && B == 1 && K == 14 && C == 16 && Hkv == 2 && page_shift == 0 && window == 0)
kern = tcm ? attn_kernel<1, 3, true, false, false, false, true> : attn_kernel<1, 3, false, false, false, false, true>;
{   // v469 FX: the attention session's decode-sliding b16 / b32 instances (SP1 = bit 50)
const bool fx1 = window != 0 && K == 1 && Hkv == 2 && page_shift == 0 && rope;
if (l1st == 3 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 8) kern = ((pt_prefetch >> 50) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 8, 1, true> : attn_kernel<1, 3, true, false, false, false, false, 8, 1>;
if (l1st == 3 && tcm && !(pt_prefetch & 4194304) && fx1 && C == 7) kern = ((pt_prefetch >> 50) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 7, 1, true> : attn_kernel<1, 3, true, false, false, false, false, 7, 1>;
}""")
# Python routing
rep("    occ8, headf, oneh = 0, False, False\n",
    "    occ8, headf, oneh = 0, False, False\n    fxs = bool(_A_FX and L == 1 and window and B in (16, 32) and ps == 1 and cfg[\"num_kv_heads\"] == 2 and cfg[\"rope_theta\"])   # v469\n")
rep("    if L == 8 and window and B in _A_SLIDE8_C and _A_SPLIT is None:\n        Ka, Ca, occ8 = 1, _A_SLIDE8_C[B], 1\n",
    "    if fxs:\n        Ka, Ca = 1, (8 if B == 16 else 7)\n    elif L == 8 and window and B in _A_SLIDE8_C and _A_SPLIT is None:\n        Ka, Ca, occ8 = 1, _A_SLIDE8_C[B], 1\n")
rep("    elif _A7 and L == 1 and (_A7 & (1 if window else 2)) and (_A7_MINB <= B or not window) and B <= 512 and not hs_ok:",
    "    elif _A7 and L == 1 and (_A7 & (1 if window else 2)) and (_A7_MINB <= B or not window) and B <= 512 and not hs_ok and not fxs:")
rep("                         | (4194304 if oneh else 0) | lce, cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])",
    "                         | (4194304 if oneh else 0) | ((1024 | (1 << 50)) if fxs else 0) | lce, cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])")
i_ = s.index('_A7_MINB = int(os.environ.get("MUSE_A7_MINB", "2"))')
j_ = s.index("\n", i_)
s = s[:j_ + 1] + '_A_FX = int(os.environ.get("MUSE_A_FX", "0"))   # v469: decode-sliding b16 / b32 on the attention session\'s FX attn_kernel (SP1, 3-stage ring)\n' + s[j_ + 1:]
open(out_f, "w").write(s)
compile(s, out_f, "exec")
print("wrote", out_f, len(s.encode()))
