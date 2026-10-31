"""v302 = v301 + WCCD: cooperative split-K flush in wgemmc / wgemm (prew bit 21, knob _WCCD default 1). The consumers
stage their partial sums in shared memory as before, then all 256 consumer threads drain the segment with red.add.v4
(instead of one side warp, which then only handles escapes / zeroing) and sync again before the buffer is reused.
H100 ablation (dev/mb/wg_ablate.py): skipping the flush entirely saved 1.5 / 2.45 / 4.4 us at T 1 / 16 / 32 on the
pooler+router wgemmc: nearly all of its T-dependent cost is the single-warp drain at the CTA's end. Kept off for the
router-first signal path (rsig) and wgemm's z-mode.
usage: python dev/build_v302.py   (reads sub_v301.py, writes sub_v302.py)"""
SRC, OUT = "sub_v301.py", "sub_v302.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


CD = r'''template <int TN> DEV void fl_stage_cd(float* d, unsigned char* fl, int rb, int tid, int wg, int wi, int lane,
                                       float* out0, float* out1, int T, int N0, int N1) {   // v302: cooperative drain
    float* fb = (float*)(fl + 32);
    const int rowb = wg * 64 + wi * 16 + (lane >> 2);
    #pragma unroll
    for (int j = 0; j < TN / 8; j++) {
        const int col = j * 8 + (lane & 3) * 2;
        #pragma unroll
        for (int h = 0; h < 2; h++) {
            fb[col * FSTR + rowb + h * 8] = d[j * 4 + h * 2];
            fb[(col + 1) * FSTR + rowb + h * 8] = d[j * 4 + h * 2 + 1];
        }
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    float* o; int ld, r0;
    if (rb * 128 < N0) { o = out0; ld = N0; r0 = rb * 128; } else { o = out1; ld = N1; r0 = (rb * 128 - N0) % N1; }
    for (int idx = tid * 4; idx < T * 128; idx += 256 * 4) {
        const int col = idx >> 7, row = idx & 127;
        red_add4(o + (size_t)col * ld + r0 + row, *(const float4*)&fb[col * FSTR + row]);
    }
    asm volatile("bar.sync 1, 256;" ::: "memory");
    #pragma unroll
    for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
}
'''
anchor = "template <int TN, int S, bool ZM = false>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel("
rep(anchor, CD + anchor)
# both kernels' flush lambdas
rep("    auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };",
    "    auto flush = [&](int rb) {\n        if (cd_) fl_stage_cd<TN>(d, fl, rb, tid, wg, wi, lane, out0, out1, T, N0, N1);\n"
    "        else fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane);\n    };", cnt=2)
# wgemm: cd_ flag + side warp
k0 = s.index("wgemm_kernel(const __grid_constant__ CUtensorMap xmap")
k1 = s.index("static void make_map_rows(", k0)
body = s[k0:k1]
o = "    constexpr bool zm = ZM;"
assert body.count(o) == 1
body = body.replace(o, o + "\n    const bool cd_ = ((prew >> 21) & 1) && !zm;   // v302: cooperative split-K flush")
o = "        if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane, cm);"
assert body.count(o) == 1
body = body.replace(o, "        if (nu > 0 && !cd_) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane, cm);")
s = s[:k0] + body + s[k1:]
# wgemmc: cd_ flag + side warp
k0 = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
k1 = s.index("static void wgemmc_launch(", k0)
body = s[k0:k1]
o = "    const int pdec = (prew >> 15) & 1;     // v273: the side warp issues them (the producer goes straight to its wait)\n"
assert body.count(o) == 1
body = body.replace(o, o + "    const bool cd_ = ((prew >> 21) & 1) && rsig == nullptr;   // v302: cooperative split-K flush\n")
o = "    if (n1 > 0) fl_drain<TN>(fl, n1, out0, out1, T, N0, N1, lane);   // v271: router segments first (staged early)"
assert body.count(o) == 1
body = body.replace(o, o.replace("if (n1 > 0)", "if (n1 > 0 && !cd_)"))
o = "        if (n2 > 0) fl_drain<TN>(fl, n2, out0, out1, T, N0, N1, lane, ~0ull, n1);"
assert body.count(o) == 1
body = body.replace(o, o.replace("if (n2 > 0)", "if (n2 > 0 && !cd_)"))
s = s[:k0] + body + s[k1:]
rep('_ext = load_inline("muse_layer_v297", ', '_ext = load_inline("muse_layer_v302", ')
# knob + call sites (bit 21)
rep("_WCMSU = int(", "_WCCD = int(os.environ.get(\"MUSE_WCCD\", \"1\"))   # v302: cooperative split-K flush in wgemmc / wgemm (prew bit 21)\n_WCMSU = int(")
rep("""            ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv_bf, qkv_bf, QKV_N, QKV_N, 1, _NOZERO[0],
                       _QWC_PREW | ((_WCMS if T > 8 else 0) << 20), st["nozi"])""",
    """            ext.wgemmc(*st["qkv_c"], data["attn_input"], qkv_bf, qkv_bf, QKV_N, QKV_N, 1, _NOZERO[0],
                       _QWC_PREW | ((_WCMS if T > 8 else 0) << 20) | (_WCCD << 21), st["nozi"])""")
rep("""(og_ << 24),""", """(og_ << 24) | (_WCCD << 21),""")
rep("""_OPREW | (_opc_field(T) << 8) | (_OPS << 16), st["nozi"])""", """_OPREW | (_opc_field(T) << 8) | (_OPS << 16) | (_WCCD << 21), st["nozi"])""")
rep("""(og_ << 24))""", """(og_ << 24) | (_WCCD << 21))""")
rep("""                   | ((_WCMS if T > 8 else 0) << 20), rfl[:1] if ert else st["nozi"])""",
    """                   | ((_WCMS if T > 8 else 0) << 20) | (_WCCD << 21), rfl[:1] if ert else st["nozi"])""")
rep("""        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW)""",
    """        ext.wgemm(st["unpooler_t"], moe, f, f, nf, nf, 1, plz if plz is not None else _NOZERO[0], _PREW | (_WCCD << 21))""")
rep("""_PREW | ((_WCMSU if T > 8 else 0) << 20), st["nozi"])""", """_PREW | ((_WCMSU if T > 8 else 0) << 20) | (_WCCD << 21), st["nozi"])""")
compile(s, OUT, "exec")
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
