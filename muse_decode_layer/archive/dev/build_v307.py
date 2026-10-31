"""v307 = v301 + WEL: compact wgemmc escape loop (prew bit 22, knob _WEL default 1): the side warp loads 32 escape
records per pass (one per lane, read-only path), then walks them one at a time with the lanes over the tokens
(record fields by shuffle, lane t adds dv * x[t, k] for t < T), unrolled 8 deep, instead of one escape per lane with
both T loops fully unrolled (~1.5K SASS instructions of side-warp code beside the consumers' hot loop at TN 32).
H100 layer-faithful bench (dev/mb/wg_abl6.py): no escapes 0 / 0.6 / 1.1 / 2.1 us faster at T 1 / 8 / 16 / 32; the earlier
'noflush' gain was a ptxas artifact (it dropped 18 of 24 HGMMAs once the accumulators were never read).
usage: python dev/build_v307.py   (reads sub_v301.py, writes sub_v307.py)"""
SRC, OUT = "sub_v301.py", "sub_v307.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


k0 = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
k1 = s.index("static void wgemmc_launch(", k0)
body = s[k0:k1]


def brep(old, new, cnt=1):
    global body
    n = body.count(old)
    assert n == cnt, (old[:90], n)
    body = body.replace(old, new)


brep("""    for (int e = e0 + lane; e < e1; e += 32) {
        const int4 r = esc[e];""", """    if ((prew >> 22) & 1) {   // v307: compact escape loop, lanes over the tokens
        for (int eb = e0; eb < e1; eb += 32) {
            int4 rr = make_int4(0, 0, 0, 0);
            if (eb + lane < e1) rr = __ldg(esc + eb + lane);
            const int n = min(32, e1 - eb);
            #pragma unroll 8
            for (int i = 0; i < n; i++) {
                const int row = __shfl_sync(0xffffffffu, rr.x, i), k = __shfl_sync(0xffffffffu, rr.y, i);
                const float dv = __int_as_float(__shfl_sync(0xffffffffu, rr.z, i)) - __int_as_float(__shfl_sync(0xffffffffu, rr.w, i));
                float* o; int ld, r2;
                if (row < N0) { o = out0; ld = N0; r2 = row; } else { o = out1; ld = N1; r2 = (row - N0) % N1; }
                if (lane < T) red_add(o + (size_t)lane * ld + r2, dv * __bfloat162float(x[(size_t)lane * K + k]));
            }
        }
    } else
    for (int e = e0 + lane; e < e1; e += 32) {
        const int4 r = esc[e];""")
s = s[:k0] + body + s[k1:]
rep('_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))', '_WEL = int(os.environ.get("MUSE_WEL", "1"))   # v307: compact wgemmc escape loop (prew bit 22)\n_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))')
rep("""                       _QWC_PREW | ((_WCMS if T > 8 else 0) << 20), st["nozi"])""",
    """                       _QWC_PREW | ((_WCMS if T > 8 else 0) << 20) | (_WEL << 22), st["nozi"])""")
rep("""_OPREW | (_opc_field(T) << 8) | (_OPS << 16), st["nozi"])""",
    """_OPREW | (_opc_field(T) << 8) | (_OPS << 16) | (_WEL << 22), st["nozi"])""")
rep("""                   | ((_WCMS if T > 8 else 0) << 20), rfl[:1] if ert else st["nozi"])""",
    """                   | ((_WCMS if T > 8 else 0) << 20) | (_WEL << 22), rfl[:1] if ert else st["nozi"])""")
rep("""_PREW | ((_WCMSU if T > 8 else 0) << 20), st["nozi"])""",
    """_PREW | ((_WCMSU if T > 8 else 0) << 20) | (_WEL << 22), st["nozi"])""")
rep('load_inline("muse_layer_v297"', 'load_inline("muse_layer_v307"')
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
