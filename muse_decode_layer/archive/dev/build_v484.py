"""v484 WXU: the v482 x-up-front idea for wgemm (o-proj at T <= 8, grid instance, K / 64 <= 16): the whole x (KC <= 16
chunks of TN x 128 B) in 3D tensor-map copies of 4 chunks right after the PDL wait; one weight copy per ring stage.
Enabled by g_cdr bit 8 (cdr_set), knob _WXUP (T <= 8). Apply on top of v483. usage: python dev/build_v484.py in.py out.py"""
import sys
src_f, out_f = sys.argv[1:3]
s = open(src_f).read()


def rep(old, new, cnt=1, where=None):
    global s
    a, b = where if where else (0, len(s))
    body = s[a:b]
    n = body.count(old)
    assert n == cnt, (n, old[:100])
    s = s[:a] + body.replace(old, new) + s[b:]


# move v482's helpers ahead of wgemm (wgemm precedes wgemmc in the source)
h0 = s.index("DEV void tma_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {   // v482")
h1 = s.index("template <int TN, int S, bool MS = false, bool XU = false>\n__global__ void __launch_bounds__(320, 1)\nwgemmc_kernel(", h0)
helpers = s[h0:h1]
s = s[:h0] + s[h1:]
anchor = "template <int TN, int S, bool ZM = false, int ZMU = 4>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel("
assert s.count(anchor) == 1
# make_map_x3 needs get_encode (defined before wgemm) and is used by both host launchers
s = s.replace(anchor, helpers + anchor.replace("int ZMU = 4>", "int ZMU = 4, bool XU = false>"))
rep("template <int TN, int S, bool ZM = false, int ZMU = 4>\nstatic void wgemm_launch(", "template <int TN, int S, bool ZM = false, int ZMU = 4, bool XU = false>\nstatic void wgemm_launch(")
rep("wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk,",
    "wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap xmap3, const unsigned char* __restrict__ wpk,")
A = s.index("wgemm_kernel(const __grid_constant__ CUtensorMap xmap")
def W():
    return (A, s.index("static void make_map_rows(", A))
rep("""constexpr int STG = ABYTES + BBYTES;
unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
uint64_t* full = (uint64_t*)(smem + S * STG);
uint64_t* empty = full + S;
uint64_t* wfull = empty + S;
unsigned char* fl = (unsigned char*)(wfull + S);
""", """constexpr int STG = ABYTES + (XU ? 0 : BBYTES);
constexpr int XSL = 16;   // v484 WXU: the whole x (KC <= 16)
unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
unsigned char* xbuf = smem + S * STG;
uint64_t* full = (uint64_t*)(xbuf + (XU ? XSL * BBYTES : 0));
uint64_t* empty = full + S;
uint64_t* wfull = empty + S;
uint64_t* xfb = wfull + S;
unsigned char* fl = (unsigned char*)(wfull + S) + (XU ? 16 : 0);
""", where=W())
rep("mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);\n",
    "mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);\nif constexpr (XU) mbar_init(smem_u32(xfb), 1);\n", where=W())
rep("mbar_expect_tx(fb, ABYTES + TN * 128);", "mbar_expect_tx(fb, ABYTES + (XU ? 0 : TN * 128));", 3, where=W())
rep("for (int i = nw0; i < npre; i++) mbar_expect_tx(smem_u32(&full[i]), ABYTES + TN * 128);",
    "for (int i = nw0; i < npre; i++) mbar_expect_tx(smem_u32(&full[i]), ABYTES + (XU ? 0 : TN * 128));", where=W())
rep("""if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);
""", """if (pcap)
for (int i = 0; i < nw0; i++) { if constexpr (XU) mbar_arrive_cta(smem_u32(&full[i])); else mbar_expect_tx(smem_u32(&full[i]), TN * 128); }
if constexpr (XU) {   // v484: the whole x, 4 chunks per 3D copy
const int nc = (KC + 3) / 4;
mbar_expect_tx(smem_u32(xfb), (uint32_t)(nc * 4 * TN * 128));
for (int c = 0; c < nc; c++) tma_3d(smem_u32(xbuf + c * 4 * BBYTES), &xmap3, 0, 0, c * 4, smem_u32(xfb));
}
""", where=W())
rep("""for (int i = 0; i < npre; i++) {
const int u = u0 + i, kc = u % KC;
tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
}""", """if constexpr (!XU) for (int i = 0; i < npre; i++) {
const int u = u0 + i, kc = u % KC;
tma_2d(smem_u32(smem + i * STG + ABYTES), &xmap, kc * 64, 0, smem_u32(&full[i]));
}""", 2, where=W())
rep("tma_2d(smem_u32(smem + slot * STG + ABYTES), &xmap, kc * 64, 0, fb);",
    "if constexpr (!XU) tma_2d(smem_u32(smem + slot * STG + ABYTES), &xmap, kc * 64, 0, fb);", where=W())
rep("PDL_WAIT();\nconst int wg = warp >> 2, wi = warp & 3;", "PDL_WAIT();\nif constexpr (XU) mbar_wait(smem_u32(xfb), 0);   // v484\nconst int wg = warp >> 2, wi = warp & 3;", where=W())
rep("const uint32_t b0 = smem_u32(smem + slot * STG + ABYTES);",
    "const uint32_t b0 = XU ? smem_u32(xbuf) + (uint32_t)((u % KC) * BBYTES) : smem_u32(smem + slot * STG + ABYTES);", where=W())
# launcher
rep("""constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024 + (ZM ? ZMU * 256 : 0);
auto k = wgemm_kernel<TN, S, ZM, ZMU>;""", """constexpr int BB = ((TN * 128 + 1023) / 1024) * 1024;
constexpr int STG = 128 * 128 + (XU ? 0 : BB);
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024 + (ZM ? ZMU * 256 : 0) + (XU ? 16 * BB + 16 : 0);
auto k = wgemm_kernel<TN, S, ZM, ZMU, XU>;""")
rep("static void wgemm_launch(const CUtensorMap& xm, const unsigned char* wpk,", "static void wgemm_launch(const CUtensorMap& xm, const CUtensorMap& xm3, const unsigned char* wpk,")
rep("launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew,",
    "launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, xm3, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew,")
# host call sites
rep("wgemm_launch<8, 8, true, 8>(xm, wp,", "wgemm_launch<8, 8, true, 8>(xm, xm, wp,")
rep("wgemm_launch<8, 6, true>(xm, wp,", "wgemm_launch<8, 6, true>(xm, xm, wp,")
a2 = s.index("void wgemm(torch::Tensor wpk")
b2 = s.index("\n}\n", a2)
body = s[a2:b2]
n0 = body.count("(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew")
assert n0 == 8, n0
body = body.replace("(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew", "(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew")
old_first = "if (TN == 8 && grid) wgemm_launch<8, 10>"
assert body.count(old_first) == 1
body = body.replace(old_first, """const bool wxu_ = ((g_cdr >> 8) & 1) && TN == 8 && grid && K / 64 <= 16 && K % 256 == 0;   // v484 WXU
CUtensorMap xm3;
if (wxu_) make_map_x3(&xm3, x.data_ptr(), T, K, TN, 4);
if (wxu_) wgemm_launch<8, 10, false, 4, true>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, grid);
else """ + old_first)
s = s[:a2] + body + s[b2:]
rep('    ext.cdr_set((_CDR if data["config"]["tokens"] >= _CDR_MINT else 0) | ((_UNPACE & 3) << 1))',
    '    ext.cdr_set((_CDR if data["config"]["tokens"] >= _CDR_MINT else 0) | ((_UNPACE & 3) << 1) | ((1 << 8) if (_WXUP and data["config"]["tokens"] <= 8) else 0))')
j = s.index("\n_XUP16 = int(")
j = s.index("\n", j + 1)
s = s[:j + 1] + '_WXUP = int(os.environ.get("MUSE_WXUP", "0"))   # v484: o-proj (wgemm) x up front at T <= 8\n' + s[j + 1:]
open(out_f, "w").write(s)
print(out_f, len(s.encode()))
