"""v309 = v301 + WES2: as v308 but the fold runs lanes over TOKENS (each lane owns one token column of the staged
buffer, so plain shared adds, no atomics): 32 records per pass by shuffle, all 32 activation loads issued before the
stage lands. v308 = v301 + WES: wgemmc escapes folded into the staged split-K partial sums (prew bit 22, knob _WES default 1).
Without rsig, the side warp walks its own CTA's segments (row blocks of units u0..u1); for each it loads the escape
records of exactly those units (esc_off is per unit) and their activation values (lanes over escapes, T loads in
flight) while the consumers still compute, waits for the segment's stage, adds dv * x[t, k] into the staged buffer
with shared atomics, then drains it with the usual red.add.v4: no per-escape global red.adds, no count-split escape
loop. H100 layer-faithful bench: executing the escapes costs 0.2 / 0.8 / 0.8 / 1.5 us at T 1 / 8 / 16 / 32 (runtime
skip == compiled out, so not code size). rsig (router-first) keeps the old path.
usage: python dev/build_v309.py   (reads sub_v301.py, writes sub_v309.py)"""
SRC, OUT = "sub_v301.py", "sub_v309.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


ES_FN = r"""template <int TN> DEV void fl_drain_es(unsigned char* fl, int u0, int u1, int KC, const int* __restrict__ esc_off,
                                       const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x, int K,
                                       float* out0, float* out1, int T, int N0, int N1, int lane) {
    uint64_t* flf = (uint64_t*)fl; uint64_t* fle = flf + 1;   // v308: escapes folded into each staged segment
    float* fb = (float*)(fl + 32);
    int f = 0;
    for (int u = u0; u < u1; f++) {
        const int rb = u / KC, ue = min(u1, (rb + 1) * KC);
        const int ea = __ldg(esc_off + u), eb = __ldg(esc_off + ue);
        bool landed = false;
        for (int c = ea; c < eb; c += 32) {   // v309: lanes over tokens (lane t owns column t of the stage)
            const int n = min(32, eb - c);
            int4 r = make_int4(0, 0, 0, 0);
            if (lane < n) r = __ldg(esc + c + lane);
            float xv[32];
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                const int k = __shfl_sync(0xffffffffu, r.y, i);
                xv[i] = (i < n && lane < T) ? __bfloat162float(x[(size_t)lane * K + k]) : 0.f;
            }
            if (!landed) { mbar_wait(smem_u32(flf), f & 1); landed = true; }
            #pragma unroll
            for (int i = 0; i < 32; i++) {
                const int rl = __shfl_sync(0xffffffffu, r.x, i) - rb * 128;
                const float dv = __int_as_float(__shfl_sync(0xffffffffu, r.z, i)) - __int_as_float(__shfl_sync(0xffffffffu, r.w, i));
                if (i < n && lane < T) fb[lane * FSTR + rl] += dv * xv[i];
            }
        }
        if (!landed) mbar_wait(smem_u32(flf), f & 1);
        __syncwarp();
        float* o; int ld, r0;
        if (rb * 128 < N0) { o = out0; ld = N0; r0 = rb * 128; } else { o = out1; ld = N1; r0 = (rb * 128 - N0) % N1; }
        for (int idx = lane * 4; idx < T * 128; idx += 128) {
            const int col = idx >> 7, row = idx & 127;
            red_add4(o + (size_t)col * ld + r0 + row, *(const float4*)&fb[col * FSTR + row]);
        }
        __syncwarp();
        if (lane == 0) mbar_arrive_cta(smem_u32(fle));
        u = ue;
    }
}
"""
anchor = "template <int TN, int S, bool MS = false>\n__global__ void __launch_bounds__(320, 1)\nwgemmc_kernel("
rep(anchor, ES_FN + anchor)
k0 = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
k1 = s.index("static void wgemmc_launch(", k0)
body = s[k0:k1]


def brep(old, new, cnt=1):
    global body
    n = body.count(old)
    assert n == cnt, (old[:90], n)
    body = body.replace(old, new)


brep("""    const int n1 = nr > 0 ? (UP + r1 - 1) / KC - (UP + r0) / KC + 1 : 0, n2 = u1 > u0 ? (u1 - 1) / KC - u0 / KC + 1 : 0;""",
     """    if (((prew >> 22) & 1) && !rsig) {   // v308: escapes folded into the staged segments (no rsig: nr == 0)
        fl_drain_es<TN>(fl, u0, u1, KC, esc_off, esc, x, K, out0, out1, T, N0, N1, lane);
        return;
    }
    const int n1 = nr > 0 ? (UP + r1 - 1) / KC - (UP + r0) / KC + 1 : 0, n2 = u1 > u0 ? (u1 - 1) / KC - u0 / KC + 1 : 0;""")
s = s[:k0] + body + s[k1:]
rep('_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))', '_WES = int(os.environ.get("MUSE_WES", "1"))   # v309: wgemmc escapes folded into the staged segments, lanes over tokens (prew bit 22)\n_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))')
rep("""                       _QWC_PREW | ((_WCMS if T > 8 else 0) << 20), st["nozi"])""",
    """                       _QWC_PREW | ((_WCMS if T > 8 else 0) << 20) | (_WES << 22), st["nozi"])""")
rep("""_OPREW | (_opc_field(T) << 8) | (_OPS << 16), st["nozi"])""",
    """_OPREW | (_opc_field(T) << 8) | (_OPS << 16) | (_WES << 22), st["nozi"])""")
rep("""                   | ((_WCMS if T > 8 else 0) << 20), rfl[:1] if ert else st["nozi"])""",
    """                   | ((_WCMS if T > 8 else 0) << 20) | (_WES << 22), rfl[:1] if ert else st["nozi"])""")
rep("""_PREW | ((_WCMSU if T > 8 else 0) << 20), st["nozi"])""",
    """_PREW | ((_WCMSU if T > 8 else 0) << 20) | (_WES << 22), st["nozi"])""")
rep('load_inline("muse_layer_v297"', 'load_inline("muse_layer_v309"')
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
