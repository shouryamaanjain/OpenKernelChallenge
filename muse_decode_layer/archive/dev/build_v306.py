"""v306 = v301 + WDR: wgemmc consumers add their split-K partial sums to global memory straight from registers
(red.global.add.f32 per accumulator element; prew bit 22, knob _WDR default 1) instead of staging them in shared
memory for the side warp's drain: no staging buffer wait, no consumer barrier, no side-warp hand-off at the CTA's
end. Off when rsig is set (router-first signal path, _ERT). H100 layer-faithful bench (dev/mb/wg_abl6.py): the
staging + drain protocol costs 1.5 / 2.3 / 3.2 / 4.7 us at T 1 / 8 / 16 / 32 (no-flush ablation).
usage: python dev/build_v306.py   (reads sub_v301.py, writes sub_v306.py)"""
SRC, OUT = "sub_v301.py", "sub_v306.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


DRED_FN = r"""template <int TN> DEV void fl_dred(float* d, int rb, int wg, int wi, int lane, float* out0, float* out1, int T, int N0, int N1) {
    float* o; int ld, r0;   // v306: split-K partial sums straight from the accumulator registers
    if (rb * 128 < N0) { o = out0; ld = N0; r0 = rb * 128; } else { o = out1; ld = N1; r0 = (rb * 128 - N0) % N1; }
    const int rowb = r0 + wg * 64 + wi * 16 + (lane >> 2);
    #pragma unroll
    for (int j = 0; j < TN / 8; j++) {
        const int col = j * 8 + (lane & 3) * 2;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            if (col < T) red_add(o + (size_t)col * ld + rowb + h * 8, d[j * 4 + h * 2]);
            if (col + 1 < T) red_add(o + (size_t)(col + 1) * ld + rowb + h * 8, d[j * 4 + h * 2 + 1]);
        }
    }
    #pragma unroll
    for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
}
"""
anchor = "template <int TN, int S, bool MS = false>\n__global__ void __launch_bounds__(320, 1)\nwgemmc_kernel("
rep(anchor, DRED_FN + anchor)
k0 = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
k1 = s.index("static void wgemmc_launch(", k0)
body = s[k0:k1]


def brep(old, new, cnt=1):
    global body
    n = body.count(old)
    assert n == cnt, (old[:90], n)
    body = body.replace(old, new)


brep("""    const int pdec = (prew >> 15) & 1;""", """    const int pdec = (prew >> 15) & 1;
    const bool dr_ = ((prew >> 22) & 1) && rsig == nullptr;   // v306: direct red.adds from the consumers' registers""")
brep("""    auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };""",
     """    auto flush = [&](int rb) {
        if (dr_) { nf++; fl_dred<TN>(d, rb, wg, wi, lane, out0, out1, T, N0, N1); }
        else fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane);
    };""")
brep("""    if (n1 > 0) fl_drain<TN>(fl, n1, out0, out1, T, N0, N1, lane);""",
     """    if (n1 > 0 && !dr_) fl_drain<TN>(fl, n1, out0, out1, T, N0, N1, lane);""")
brep("""        if (n2 > 0) fl_drain<TN>(fl, n2, out0, out1, T, N0, N1, lane, ~0ull, n1);""",
     """        if (n2 > 0 && !dr_) fl_drain<TN>(fl, n2, out0, out1, T, N0, N1, lane, ~0ull, n1);""")
s = s[:k0] + body + s[k1:]
rep('_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))', '_WDR = int(os.environ.get("MUSE_WDR", "1"))   # v306: wgemmc direct split-K red.adds (prew bit 22)\n_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))')
rep("""                       _QWC_PREW | ((_WCMS if T > 8 else 0) << 20), st["nozi"])""",
    """                       _QWC_PREW | ((_WCMS if T > 8 else 0) << 20) | (_WDR << 22), st["nozi"])""")
rep("""_OPREW | (_opc_field(T) << 8) | (_OPS << 16), st["nozi"])""",
    """_OPREW | (_opc_field(T) << 8) | (_OPS << 16) | (_WDR << 22), st["nozi"])""")
rep("""                   | ((_WCMS if T > 8 else 0) << 20), rfl[:1] if ert else st["nozi"])""",
    """                   | ((_WCMS if T > 8 else 0) << 20) | (_WDR << 22), rfl[:1] if ert else st["nozi"])""")
rep("""_PREW | ((_WCMSU if T > 8 else 0) << 20), st["nozi"])""",
    """_PREW | ((_WCMSU if T > 8 else 0) << 20) | (_WDR << 22), st["nozi"])""")
rep('load_inline("muse_layer_v297"', 'load_inline("muse_layer_v306"')
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
