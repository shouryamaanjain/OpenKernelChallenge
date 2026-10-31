"""v303 = v302 + WEF: the wgemmc side warp applies its escape share FIRST (prew bit 22, knob _WEF default 1): its two
escape records per lane are loaded before the grid-dependency wait (static weights), every activation load of both is
issued in one round trip after it, and the red.adds go out before the router drain, instead of between the router
drain and the pooler drains (where two dependent global round trips per escape, queued behind the TMA stream, delayed
the final drain). Records past 64 per CTA fall back to the old loop. H100 ablation (dev/mb/wg_ablate.py, rsig on):
no escapes 1.3 / 0.6 / 2.1 us faster at T 1 / 16 / 32; no reds no faster. Also _WCCD default 0 (unvalidated).
usage: python dev/build_v303.py   (reads sub_v302.py, writes sub_v303.py)"""
SRC, OUT = "sub_v302.py", "sub_v303.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


OLD_HEAD = """    if (warp == 9) {
    const int etot = esc_off[U];
    const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);
    if (pdec && lane == 0) {   // v273: the paced pre-wait weight tiles (at most pcap in flight)"""
NEW_HEAD = """    if (warp == 9) {
    const int etot = esc_off[U];
    const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);
    const bool ef_ = (prew >> 22) & 1;   // v303: escapes first (records before the wait, one activation round trip)
    const bool va = ef_ && e0 + lane < e1, vb = ef_ && e0 + 32 + lane < e1;
    int4 ea = make_int4(0, 0, 0, 0), eb = make_int4(0, 0, 0, 0);
    if (va) ea = __ldg(esc + e0 + lane);
    if (vb) eb = __ldg(esc + e0 + 32 + lane);
    if (pdec && lane == 0) {   // v273: the paced pre-wait weight tiles (at most pcap in flight)"""
rep(OLD_HEAD, NEW_HEAD)

OLD_MID = """    __syncwarp();
    PDL_WAIT();
    for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    const int n1 = nr > 0 ? (UP + r1 - 1) / KC - (UP + r0) / KC + 1 : 0, n2 = u1 > u0 ? (u1 - 1) / KC - u0 / KC + 1 : 0;
    if (n1 > 0 && !cd_) fl_drain<TN>(fl, n1, out0, out1, T, N0, N1, lane);   // v271: router segments first (staged early)
    for (int e = e0 + lane; e < e1; e += 32) {
        const int4 r = esc[e];
        const int row = r.x, k = r.y;
        const float wv = __int_as_float(r.z), vv = __int_as_float(r.w);
        float* o; int ld, r2;
        if (row < N0) { o = out0; ld = N0; r2 = row; } else { o = out1; ld = N1; r2 = (row - N0) % N1; }
        const float dv = wv - vv;
        float xv[TN];
        #pragma unroll
        for (int t = 0; t < TN; t++) xv[t] = t < T ? __bfloat162float(x[(size_t)t * K + k]) : 0.f;
        #pragma unroll
        for (int t = 0; t < TN; t++)
            if (t < T) red_add(o + (size_t)t * ld + r2, dv * xv[t]);
    }
    {"""
NEW_MID = """    __syncwarp();
    PDL_WAIT();
    auto esc_apply = [&](const int4 r, const float (&xv)[TN]) {
        const int row = r.x;
        const float dv = __int_as_float(r.z) - __int_as_float(r.w);
        float* o; int ld, r2;
        if (row < N0) { o = out0; ld = N0; r2 = row; } else { o = out1; ld = N1; r2 = (row - N0) % N1; }
        #pragma unroll
        for (int t = 0; t < TN; t++)
            if (t < T) red_add(o + (size_t)t * ld + r2, dv * xv[t]);
    };
    auto esc_loop = [&](int ebeg) {
        for (int e = ebeg + lane; e < e1; e += 32) {
            const int4 r = esc[e];
            float xv[TN];
            #pragma unroll
            for (int t = 0; t < TN; t++) xv[t] = t < T ? __bfloat162float(x[(size_t)t * K + r.y]) : 0.f;
            esc_apply(r, xv);
        }
    };
    if (ef_) {
        float xa[TN], xb[TN];
        #pragma unroll
        for (int t = 0; t < TN; t++) {
            xa[t] = (va && t < T) ? __bfloat162float(x[(size_t)t * K + ea.y]) : 0.f;
            xb[t] = (vb && t < T) ? __bfloat162float(x[(size_t)t * K + eb.y]) : 0.f;
        }
        for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
        if (va) esc_apply(ea, xa);
        if (vb) esc_apply(eb, xb);
        esc_loop(e0 + 64);
    } else {
        for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
    }
    const int n1 = nr > 0 ? (UP + r1 - 1) / KC - (UP + r0) / KC + 1 : 0, n2 = u1 > u0 ? (u1 - 1) / KC - u0 / KC + 1 : 0;
    if (n1 > 0 && !cd_) fl_drain<TN>(fl, n1, out0, out1, T, N0, N1, lane);   // v271: router segments first (staged early)
    if (!ef_) esc_loop(e0);
    {"""
rep(OLD_MID, NEW_MID)

rep('_WCCD = int(os.environ.get("MUSE_WCCD", "1"))', '_WCCD = int(os.environ.get("MUSE_WCCD", "0"))')
rep("# v302: cooperative split-K flush in wgemmc / wgemm (prew bit 21)",
    "# v302: cooperative split-K flush in wgemmc / wgemm (prew bit 21)\n"
    '_WEF = int(os.environ.get("MUSE_WEF", "1"))   # v303: wgemmc escapes first (prew bit 22)')
rep("""                       _QWC_PREW | ((_WCMS if T > 8 else 0) << 20) | (_WCCD << 21), st["nozi"])""",
    """                       _QWC_PREW | ((_WCMS if T > 8 else 0) << 20) | (_WCCD << 21) | (_WEF << 22), st["nozi"])""")
rep("""_OPREW | (_opc_field(T) << 8) | (_OPS << 16) | (_WCCD << 21), st["nozi"])""",
    """_OPREW | (_opc_field(T) << 8) | (_OPS << 16) | (_WCCD << 21) | (_WEF << 22), st["nozi"])""")
rep("""                   | ((_WCMS if T > 8 else 0) << 20) | (_WCCD << 21), rfl[:1] if ert else st["nozi"])""",
    """                   | ((_WCMS if T > 8 else 0) << 20) | (_WCCD << 21) | (_WEF << 22), rfl[:1] if ert else st["nozi"])""")
rep("""_PREW | ((_WCMSU if T > 8 else 0) << 20) | (_WCCD << 21), st["nozi"])""",
    """_PREW | ((_WCMSU if T > 8 else 0) << 20) | (_WCCD << 21) | (_WEF << 22), st["nozi"])""")
rep('load_inline("muse_layer_v302"', 'load_inline("muse_layer_v303"')
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
