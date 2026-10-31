"""v297 = v296 + WCMS: wgemmc's consumers can run mma.sync (m16n8k16) instead of register-operand wgmma for TN >= 16.
On the H200 the 12-bit pooler + router GEMV slows down with tokens (stamps: 14.3 / 16.8 / 19.0 us at T 1 / 16 / 32 for
the same 58.7 MB, DRAM floor 12.9): the decode and the RS wgmma do not overlap, while mma.sync overlaps the decode (moe
session's W-path measurements). The decoded A fragments (ct_decode) are already in mma.sync's A layout and the wgmma
accumulator order equals mma.sync's, so only the MMA issue changes: B fragments by ldmatrix.x4 from the 128B-swizzled x
tile, one empty-barrier arrival per warp (count 8) right after its MMAs. Runtime flag: prew bit 20 (knob _WCMS, default
1 = on for 8 < T <= 32; the H100 is DRAM-bound here, so the H200 decides).
usage: python dev/build_v297.py   (reads sub_v296.py, writes sub_v297.py)"""
SRC, OUT = "sub_v296.py", "sub_v297.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


# kernel template + barrier count
rep("""template <int TN, int S>
__global__ void __launch_bounds__(320, 1)
wgemmc_kernel(""", """template <int TN, int S, bool MS = false>
__global__ void __launch_bounds__(320, 1)
wgemmc_kernel(""")
old_init = "        for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), 2); mbar_init(smem_u32(&wfull[i]), 1); }\n        mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);"
assert s.count(old_init) >= 1, s.count(old_init)
# the first occurrence belongs to wgemmc_kernel? check by locating inside the wgemmc kernel body
k0 = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
k1 = s.index("static void wgemmc_launch(", k0)
body = s[k0:k1]
assert body.count(old_init) == 1, body.count(old_init)
body = body.replace(old_init, old_init.replace("mbar_init(smem_u32(&empty[i]), 2)", "mbar_init(smem_u32(&empty[i]), MS ? 8 : 2)"))
old_step = """        ct_decode(tp, warp, lane, A);
        const uint32_t b0 = smem_u32(tp + CT_SLOT);
        wg_fence();
        #pragma unroll
        for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));
        wg_commit();
        wg_wait<1>();
        if (ii > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));
    };"""
new_step = """        ct_decode(tp, warp, lane, A);
        const uint32_t b0 = smem_u32(tp + CT_SLOT);
        if constexpr (MS) {   // v297: mma.sync m16n8k16, B fragments by ldmatrix.x4 from the 128B-swizzled x tile
            const int mi = lane >> 3, rr = lane & 7;
            #pragma unroll
            for (int k = 0; k < 4; k++) {
                const uint4 a = make_uint4(A[k][0], A[k][1], A[k][2], A[k][3]);
                #pragma unroll
                for (int j = 0; j < TN / 8; j += 2) {
                    const int tok = 8 * (j + (mi >> 1)) + rr, ch = 2 * k + (mi & 1);
                    uint32_t q0, q1, q2, q3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
                                 : "=r"(q0), "=r"(q1), "=r"(q2), "=r"(q3) : "r"(b0 + tok * 128 + ((ch ^ (tok & 7)) << 4)));
                    mma16816(&d[j * 4], a, q0, q1);
                    if (j + 1 < TN / 8) mma16816(&d[(j + 1) * 4], a, q2, q3);
                }
            }
            __syncwarp();
            if (ii > i0 && lane == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));   // lagged release (as the wgmma path)
        } else {
        wg_fence();
        #pragma unroll
        for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));
        wg_commit();
        wg_wait<1>();
        if (ii > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));
        }
    };"""
assert body.count(old_step) == 1
body = body.replace(old_step, new_step)
old_run = """            if (u < seg_end) { step(A0, i, i0); ++u; ++i; }
            wg_wait<0>();
            if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
            flush(rb);"""
new_run = """            if (u < seg_end) { step(A0, i, i0); ++u; ++i; }
            if constexpr (!MS) {
                wg_wait<0>();
                if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
            } else {
                __syncwarp();
                if (lane == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
            }
            flush(rb);"""
assert body.count(old_run) == 1
body = body.replace(old_run, new_run)
s = s[:k0] + body + s[k1:]
# launcher: template MS + dispatch on prew bit 20
rep("""template <int TN, int S>
static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs) {
    constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;
    auto k = wgemmc_kernel<TN, S>;""", """template <int TN, int S, bool MS = false>
static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
                          float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs) {
    constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
    size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;
    auto k = wgemmc_kernel<TN, S, MS>;""")
rep("""    else if (TN == 16) wgemmc_launch<16, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
    else if (TN == 24) wgemmc_launch<24, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
    else wgemmc_launch<32, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);""",
"""    else if (TN == 16 && ((prew >> 20) & 1)) wgemmc_launch<16, 10, true>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);   // v297
    else if (TN == 24 && ((prew >> 20) & 1)) wgemmc_launch<24, 10, true>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
    else if (TN == 32 && ((prew >> 20) & 1)) wgemmc_launch<32, 10, true>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
    else if (TN == 16) wgemmc_launch<16, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
    else if (TN == 24) wgemmc_launch<24, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
    else wgemmc_launch<32, 10>(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);""")
rep('_ext = load_inline("muse_layer_v296", ', '_ext = load_inline("muse_layer_v297", ')
# knob + the pooler call site (T <= 32 path)
rep("_BND6 = int(", "_WCMS = int(os.environ.get(\"MUSE_WCMS\", \"1\"))   # v297: wgemmc mma.sync consumers for 8 < T <= 32 (prew bit 20)\n_BND6 = int(")
old_call = """        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],
                   (_PREW_E if (_BND4_ET and T <= 8) else _PREW) | (_pc_field(T) << 8) | ((_PSS if T <= 8 else 0) << 16), rfl[:1] if ert else st["nozi"])"""
new_call = """        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],
                   (_PREW_E if (_BND4_ET and T <= 8) else _PREW) | (_pc_field(T) << 8) | ((_PSS if T <= 8 else 0) << 16)
                   | ((_WCMS if T > 8 else 0) << 20), rfl[:1] if ert else st["nozi"])"""
rep(old_call, new_call)
compile(s, OUT, "exec")
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
