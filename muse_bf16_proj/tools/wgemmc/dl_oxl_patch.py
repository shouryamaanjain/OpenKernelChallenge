#!/usr/bin/env python3
"""Layer patch: OXL = the o-proj wgemm with its first-ring x tiles staged by the consumers through plain ld.global.

In wgemm_kernel the producer TMA-loads each stage's x tile after its PDL wait, behind its own pre-wait W units still in
the SM's TMA FIFO. OX instances (new template parameter OX, existing instances unchanged): after the PDL wait the 256
consumer threads load the x tiles of units i < min(nu, S) with ld.global.cg (one 16 B chunk each per unit), st.shared
them in the TMA 128B-swizzle layout, fence.proxy.async + named barrier 2; the producer drops those x TMAs and their tx
bytes (units >= S, only at T 9..32 where S = 6 < 8 units, keep the TMA x path). x comes in through the ZM-only zr
argument. Selected by g_cdr bit 3 (unused by every kernel) for the o-proj shapes: TN 8 with a grid (T <= 8), TN 16 / 32
with the default grid (T 9..32). Knob MUSE_OXL (default 0).
usage: dl_oxl_patch.py BASE OUT [--rename SFX] [--default 0|1]
"""
import sys

base, out = sys.argv[1], sys.argv[2]
arg = lambda k, d="": sys.argv[sys.argv.index(k) + 1] if k in sys.argv else d
rename, dflt = arg("--rename"), arg("--default", "0")
s = open(base).read()
a0 = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
a1 = s.index('"""', a0)
cu = s[a0:a1]


def rep1(t, a, b):
    assert t.count(a) == 1, (t.count(a), a[:100])
    return t.replace(a, b)


def repn(t, a, b, n):
    assert t.count(a) == n, (t.count(a), n, a[:100])
    return t.replace(a, b)


k0 = cu.index("template <int TN, int S, bool ZM = false, int ZMU = 4>\n__global__")
k1 = cu.index("static void make_map_rows")
K = cu[k0:k1]
K = rep1(K, "template <int TN, int S, bool ZM = false, int ZMU = 4>\n__global__", "template <int TN, int S, bool ZM = false, int ZMU = 4, bool OX = false>\n__global__")
# producer: first-fill units (i < npre <= S) carry only W bytes for OX; their x TMAs are dropped
K = rep1(K, """} else {
const uint32_t fb = smem_u32(&full[i]);
mbar_expect_tx(fb, ABYTES + TN * 128);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
}
}
PDL_WAIT();""", """} else {
const uint32_t fb = smem_u32(&full[i]);
mbar_expect_tx(fb, ABYTES + (OX ? 0 : TN * 128));
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, fb);
}
}
PDL_WAIT();""")
K = rep1(K, "for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);",
         "for (int i = 0; i < nw0; i++) { if constexpr (OX) mbar_arrive_cta(smem_u32(&full[i])); else mbar_expect_tx(smem_u32(&full[i]), TN * 128); }")
K = rep1(K, "for (int i = nw0; i < npre; i++) mbar_expect_tx(smem_u32(&full[i]), ABYTES + TN * 128);",
         "for (int i = nw0; i < npre; i++) mbar_expect_tx(smem_u32(&full[i]), ABYTES + (OX ? 0 : TN * 128));")
K = repn(K, """for (int i = 0; i < npre; i++) {
const int u = u0 + i, kc = u % KC;
tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
}""", """if constexpr (!OX) for (int i = 0; i < npre; i++) {
const int u = u0 + i, kc = u % KC;
tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
}""", 2)
K = rep1(K, """for (int i = nw0; i < npre; i++) {
const uint32_t fb = smem_u32(&full[i]);
mbar_expect_tx(fb, ABYTES + TN * 128);""", """for (int i = nw0; i < npre; i++) {
const uint32_t fb = smem_u32(&full[i]);
mbar_expect_tx(fb, ABYTES + (OX ? 0 : TN * 128));""")
# consumers: stage the first-fill x tiles with plain loads after the PDL wait
K = rep1(K, """PDL_WAIT();
const int wg = warp >> 2, wi = warp & 3;""", """PDL_WAIT();
if constexpr (OX) {
static_assert(!ZM && TN * 8 <= 256, "OX");
const int nx = nu < S ? nu : S, t = tid >> 3, c = tid & 7;
const __nv_bfloat16* xo = reinterpret_cast<const __nv_bfloat16*>(zr);
uint4 xv[S];
#pragma unroll
for (int i = 0; i < S; i++) xv[i] = (i < nx && t < T) ? __ldcg((const uint4*)(xo + (size_t)t * K + (size_t)((u0 + i) % KC) * 64 + c * 8)) : make_uint4(0u, 0u, 0u, 0u);
#pragma unroll
for (int i = 0; i < S; i++)
if (i < nx && t < TN) asm volatile("st.shared.v4.u32 [%0], {%1, %2, %3, %4};" :: "r"(smem_u32(smem + i * STG + ABYTES) + (uint32_t)(t * 128 + ((c ^ (t & 7)) << 4))),
"r"(xv[i].x), "r"(xv[i].y), "r"(xv[i].z), "r"(xv[i].w) : "memory");
asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
asm volatile("bar.sync 2, 256;" ::: "memory");
}
const int wg = warp >> 2, wi = warp & 3;""")
cu = cu[:k0] + K + cu[k1:]
cu = rep1(cu, "template <int TN, int S, bool ZM = false, int ZMU = 4>\nstatic void wgemm_launch(", "template <int TN, int S, bool ZM = false, int ZMU = 4, bool OX = false>\nstatic void wgemm_launch(")
cu = rep1(cu, "auto k = wgemm_kernel<TN, S, ZM, ZMU>;", "auto k = wgemm_kernel<TN, S, ZM, ZMU, OX>;")
cu = rep1(cu, "if (TN == 8 && grid) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid);",
          "const float* xr_ = (const float*)x.data_ptr();\n"
          "if (TN == 8 && grid && (g_cdr & 8)) wgemm_launch<8, 10, false, 4, true>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid, nullptr, 0, 0, 0, 0, xr_);\n"
          "else if (TN == 16 && !grid && (g_cdr & 8)) wgemm_launch<16, 6, false, 4, true>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 132, nullptr, 0, 0, 0, 0, xr_);\n"
          "else if (TN == 32 && !grid && (g_cdr & 8)) wgemm_launch<32, 6, false, 4, true>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, 132, nullptr, 0, 0, 0, 0, xr_);\n"
          "else if (TN == 8 && grid) wgemm_launch<8, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid);")
s = s[:a0] + cu + s[a1:]
s = rep1(s, '    ext.cdr_set((_CDR if data["config"]["tokens"] >= _CDR_MINT else 0) | ((_UNPACE & 3) << 1))',
         '    ext.cdr_set((_CDR if data["config"]["tokens"] >= _CDR_MINT else 0) | ((_UNPACE & 3) << 1) | (8 if _OXL else 0))')
s = rep1(s, '_OPREW = int(os.environ.get("MUSE_OPREW", "6"))\n', '_OPREW = int(os.environ.get("MUSE_OPREW", "6"))\n_OXL = int(os.environ.get("MUSE_OXL", "%s"))\n' % dflt)
if rename:
    s = rep1(s, 'load_inline("muse_layer_v384", ', 'load_inline("muse_layer_v384%s", ' % rename)
    s = rep1(s, 'load_inline("muse_layer_v388_uk", ', 'load_inline("muse_layer_v388_uk%s", ' % rename)
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes (+%d)" % (len(s.encode()) - len(open(base).read().encode())))
