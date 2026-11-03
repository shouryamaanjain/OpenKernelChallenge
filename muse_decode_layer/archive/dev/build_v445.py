# v445 CDR: the CTA's LAST split-K segment is drained cooperatively by the 256 consumer threads (red.global.add.v4 from
# the staged smem block) instead of the single drain warp (local d32 stamps: the drain warp needed ~1.0-1.3 us after the
# consumers' last flush). Plain wgemm (not z-mode) and wgemmc (not with rsig); host switch g_cdr (cdr_set), knob _CDR.
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:100], s.count(old))
    s = s.replace(old, new)
# 1. cooperative last-segment stage + drain (after fl_drain's definition)
rep("template <int TN> DEV void fl_drain(unsigned char* fl, int nseg, float* out0, float* out1, int T, int N0, int N1, int lane,\n",
"""template <int TN> DEV void fl_last(float* d, unsigned char* fl, int rb, int nf, int tid, int wg, int wi, int lane,
float* out0, float* out1, int T, int N0, int N1) {   // v445 CDR
uint64_t* flf = (uint64_t*)fl; uint64_t* fle = flf + 1;
float* fb = (float*)(fl + 32);
mbar_wait(smem_u32(fle), (nf & 1) ^ 1);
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
}
template <int TN> DEV void fl_drain(unsigned char* fl, int nseg, float* out0, float* out1, int T, int N0, int N1, int lane,
""")
# 2. wgemm kernel: param, drain count, last flush
rep("const float* __restrict__ zgs2, const float* __restrict__ zpw, float* __restrict__ zss) {",
    "const float* __restrict__ zgs2, const float* __restrict__ zpw, float* __restrict__ zss, int cdr) {")
rep("if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1, out0, out1, T, N0, N1, lane, cm);\nreturn;",
    "if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1 - ((cdr && !zm) ? 1 : 0), out0, out1, T, N0, N1, lane, cm);\nreturn;")
rep("""wg_wait<0>();
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
flush(rb);
}
}
static void make_map_rows(""", """wg_wait<0>();
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
if (cdr && !zm && u >= u1) fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1);
else flush(rb);
}
}
static void make_map_rows(""")
# 3. wgemm launcher
rep("""launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew,
wm_base, wm_U, wm_G, wm_skip, wm_n, zr, zids, zls, zgs2, zpw, zss);""",
"""launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew,
wm_base, wm_U, wm_G, wm_skip, wm_n, zr, zids, zls, zgs2, zpw, zss, (ZM ? 0 : g_cdr));""")
# 4. wgemmc kernel
rep("const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,\nint* __restrict__ rsig) {",
    "const int* __restrict__ esc_off, const int4* __restrict__ esc, const __nv_bfloat16* __restrict__ x,\nint* __restrict__ rsig, int cdr) {")
rep("if (n1 > 0) fl_drain<TN>(fl, n1, out0, out1, T, N0, N1, lane);",
    "const bool cdr_ = cdr && !rsig;\nif (n1 > 0) fl_drain<TN>(fl, n1 - ((cdr_ && n2 == 0) ? 1 : 0), out0, out1, T, N0, N1, lane);")
rep("if (n2 > 0) fl_drain<TN>(fl, n2, out0, out1, T, N0, N1, lane, ~0ull, n1);",
    "if (n2 > 0) fl_drain<TN>(fl, n2 - (cdr_ ? 1 : 0), out0, out1, T, N0, N1, lane, ~0ull, n1);")
rep("""if constexpr (!MS) {
wg_wait<0>();
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
} else {
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}
flush(rb);
}
};
run(UP + r0, UP + r1);
run(u0, u1);""", """if constexpr (!MS) {
wg_wait<0>();
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
} else {
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}
if (cdr && !rsig && u >= ub && ub == last_end) fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1);
else flush(rb);
}
};
run(UP + r0, UP + r1);
run(u0, u1);""")
rep("int i = 0;\nauto run = [&](int ua, int ub) {", "int i = 0;\nconst int last_end = u1 > u0 ? u1 : UP + r1;   // v445: the CTA's final segment ends here\nauto run = [&](int ua, int ub) {")
rep("launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs);",
    "launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs, g_cdr);")
# 5. host switch (defined before the first launcher that uses it)
rep("template <int TN> DEV void fl_last(", "static int g_cdr = 0;\nvoid cdr_set(int64_t v) { g_cdr = (int)v; }\ntemplate <int TN> DEV void fl_last(")
rep('CPP_SRC = """\n', 'CPP_SRC = """\nvoid cdr_set(int64_t v);\n')
rep('functions=["wgemmc", ', 'functions=["cdr_set", "wgemmc", ')
# 6. python: set per call
rep("def kernel_fn(data, st):\n    ext = _load()\n", "def kernel_fn(data, st):\n    ext = _load()\n    ext.cdr_set(_CDR if data[\"config\"][\"tokens\"] >= _CDR_MINT else 0)\n")
rep('_UZK = int(os.environ.get("MUSE_UZK", "0"))', '_CDR = int(os.environ.get("MUSE_CDR", "0"))   # v445: cooperative drain of the last split-K segment\n_CDR_MINT = int(os.environ.get("MUSE_CDR_MINT", "1"))   # v445: CDR for T >= this\n_UZK = int(os.environ.get("MUSE_UZK", "0"))')
open(out, "w").write(s)
print(out, len(s.encode()))
