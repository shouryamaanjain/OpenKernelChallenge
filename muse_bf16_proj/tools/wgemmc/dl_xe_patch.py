#!/usr/bin/env python3
"""Layer patch: XE = XM (T<=8 pooler+router) with the escape warp fed by a per-CTA padded escape table.

The default escape warp loads esc_off[U] (DRAM-cold) to compute its range, then its records, after the weight stream
started (behind the SM's in-flight TMA bytes). XE builds esc_cta[132][64] (int4, row -1 = empty) at prepare with the
same per-CTA split (etot * b / 132) and loads its two records per lane as the warp's first instructions, before the
pre-wait weight claims. Template value XM = 3 (consumer identical to XM = 1), prew bit 24, knob MUSE_XEC (default 0).
usage: dl_xe_patch.py BASE OUT [--rename SFX] [--default 0|1]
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


cu = rep1(cu, 'static_assert(!XM || (XU && TN == 8 && !MS), "XM: TN 8 with the resident x range");',
          'static_assert(!XM || (XU && TN == 8 && !MS), "XM: TN 8 with the resident x range");\nstatic_assert(XM != 3 || XU, "XE");')
cu = rep1(cu, """if (warp == 9) {
const int etot = esc_off[U];
const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);""",
          """if (warp == 9) {
int4 xer[2];
if constexpr (XM == 3) { const int4* ec = esc + (size_t)blockIdx.x * 64; xer[0] = __ldg(ec + lane); xer[1] = __ldg(ec + lane + 32); }
const int etot = XM == 3 ? 0 : esc_off[U];
const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);""")
cu = rep1(cu, """for (int e = e0 + lane; e < e1; e += 32) {
const int4 r = esc[e];""", """for (int e = XM == 3 ? 0 : e0 + lane; XM == 3 ? e < 2 : e < e1; e += XM == 3 ? 1 : 32) {
const int4 r = XM == 3 ? xer[e] : esc[e];
if (XM == 3 && r.x < 0) continue;""")
cu = rep1(cu, "if (xu_ && ((prew >> 30) & 1)) wgemmc_launch<8, 8, false, true, 2>(",
          "if (xu_ && ((prew >> 24) & 1)) wgemmc_launch<8, 8, false, true, 3>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);\n"
          "else if (xu_ && ((prew >> 30) & 1)) wgemmc_launch<8, 8, false, true, 2>(")
s = s[:a0] + cu + s[a1:]
# prepare: per-CTA escape table next to pr_c
s = rep1(s, '''        "pr_c": _ct_compress(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),''',
         '''        "pr_c": _ct_compress(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),''')
s = rep1(s, "def _ct_decompress(ct, N, K):", '''def _ct_esc_cta(eo, es, G=132, NS=64):
    """XE: per-CTA padded escape table (same split as the kernel's etot * b / G); None if a CTA needs > NS records."""
    etot = int(eo[-1].item())
    cut = [(etot * b) // G for b in range(G + 1)]
    if max(cut[b + 1] - cut[b] for b in range(G)) > NS:
        return None
    t = torch.full((G * NS, 4), -1, dtype=torch.int32, device=es.device)
    for b in range(G):
        n = cut[b + 1] - cut[b]
        if n:
            t[b * NS:b * NS + n] = es[cut[b]:cut[b + 1]]
    return t.contiguous()

def _ct_decompress(ct, N, K):''')
s = rep1(s, '''    st["a1"], st["b1"] = _residual_coefficients(weights["attn_residual_gate"])''',
         '''    _xet = _ct_esc_cta(st["pr_c"][1], st["pr_c"][2])
    st["pr_cxe"] = (st["pr_c"][0], st["pr_c"][1], _xet) if _xet is not None else None
    st["a1"], st["b1"] = _residual_coefficients(weights["attn_residual_gate"])''')
s = rep1(s, '''        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],''',
         '''        xe_ = bool(_XEC and _XMC == 1 and _XUP and T <= 8 and st.get("pr_cxe") is not None)
        ext.wgemmc(*(st["pr_cxe"] if xe_ else st["pr_c"]), h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],''')
s = rep1(s, '''| (((_XMC & 3) << 29) if (_XMC and _XUP and T <= 8) else 0), rfl[:1] if ert else st["nozi"])''',
         '''| (((_XMC & 3) << 29) if (_XMC and _XUP and T <= 8) else 0) | ((1 << 24) if xe_ else 0), rfl[:1] if ert else st["nozi"])''')
s = rep1(s, '_XMC = int(os.environ.get("MUSE_XMC", "1"))\n', '_XMC = int(os.environ.get("MUSE_XMC", "1"))\n_XEC = int(os.environ.get("MUSE_XEC", "%s"))\n' % dflt)
if rename:
    s = rep1(s, 'load_inline("muse_layer_v384", ', 'load_inline("muse_layer_v384%s", ' % rename)
compile(s, out, "exec")
open(out, "w").write(s)
print(out, len(s.encode()), "bytes (+%d)" % (len(s.encode()) - len(open(base).read().encode())))
