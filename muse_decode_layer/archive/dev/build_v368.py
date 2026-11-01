"""v368 = v363 + EW10: wgemmc (the T <= 32 pooler + router 12-bit GEMV) gets an 11th warp that runs the escape loop, so
the side warp 9 only drains the split-K partial sums (local ablation: escapes + drains on one warp cost 3.4 us at d32,
1.4 at d16 vs 1.65 / 1.6 separately -> the escape loop's queued x loads delay the drains). Knob _EW10 (1 = T > 8,
2 = all T; prew bit 24 -> 352 threads).
usage: python3 dev/build_v368.py sub_v363.py sub_v368.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()


def rp(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


# wgemmc kernel: launch bounds for up to 352 threads; warp 10 = escapes; warp 9 skips them when bit 24 is set
i = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
j = s.rfind("__launch_bounds__(320, 1)", 0, i)
assert i - j < 200
s = s[:j] + "__launch_bounds__(352, 1)" + s[j + len("__launch_bounds__(320, 1)"):]
rp("""    if (warp == 9) {
    const int etot = esc_off[U];
    const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);""",
   """    const bool ew10 = (prew >> 24) & 1;   // v368: warp 10 runs the escape loop
    if (warp == 10) {
        const int etot = esc_off[U];
        const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = (int)((long)etot * (blockIdx.x + 1) / gridDim.x);
        PDL_WAIT();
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
        return;
    }
    if (warp == 9) {
    const int etot = esc_off[U];
    const int e0 = (int)((long)etot * blockIdx.x / gridDim.x), e1 = ew10 ? e0 : (int)((long)etot * (blockIdx.x + 1) / gridDim.x);""")
rp("""    launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp,""",
   """    launch_pdl(k, dim3(132), dim3(((prew >> 24) & 1) ? 352 : 320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp,""")
rp("""                   | ((_WCMS if T > 8 else 0) << 20), rfl[:1] if ert else st["nozi"])""",
   """                   | ((_WCMS if T > 8 else 0) << 20) | ((1 << 24) if ((_EW10 > 1 or (_EW10 and T > 8)) and not ert) else 0), rfl[:1] if ert else st["nozi"])""")
rp('_YTOK = int(os.environ.get("MUSE_YTOK", "1"))', '_EW10 = int(os.environ.get("MUSE_EW10", "1"))   # v368: wgemmc escape loop on its own warp (1: T > 8, 2: all T)\n_YTOK = int(os.environ.get("MUSE_YTOK", "1"))')
open(out, "w").write(s)
print("wrote", out, len(s))
