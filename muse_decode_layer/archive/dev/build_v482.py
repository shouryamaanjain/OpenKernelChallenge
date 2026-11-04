"""v482 XUP (pooler x range up front): for TN 8 / S 8 (T <= 8), wgemmc loads each CTA's whole x range (its units' K chunks:
nu <= 35 tiles of TN x 128 B) right after the PDL wait with 3D tensor-map copies of XG = 4 chunks, on one barrier; each ring
stage then carries only its 12.4 KB weight copy (the proj session: Hopper caps ~8 outstanding TMA copies per SM, and our
per-stage x tile spent half of them). Ring slots drop their x area (STG = CT_SLOT), + 48 x slots (48 KB). Template bool XU,
prew bit 28, knob _XUP (T <= 8). Apply on top of v480. usage: python dev/build_v482.py in.py out.py"""
import sys
src_f, out_f = sys.argv[1:3]
s = open(src_f).read()


def rep(old, new, cnt=1, where=None):
    global s
    if where is None:
        n = s.count(old)
        assert n == cnt, (n, old[:100])
        s = s.replace(old, new)
    else:
        a, b = where
        body = s[a:b]
        n = body.count(old)
        assert n == cnt, (n, old[:100])
        s = s[:a] + body.replace(old, new) + s[b:]


# helpers: placed right before the wgemmc kernel template (the main module's source only)
_anchor = "template <int TN, int S, bool MS = false>\n__global__ void __launch_bounds__(320, 1)\nwgemmc_kernel("
assert s.count(_anchor) == 1, s.count(_anchor)
s = s.replace(_anchor, """DEV void tma_3d(uint32_t dst, const CUtensorMap* map, int c0, int c1, int c2, uint32_t bar) {   // v482
asm volatile("cp.async.bulk.tensor.3d.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1, {%2, %3, %4}], [%5];"
:: "r"(dst), "l"((uint64_t)map), "r"(c0), "r"(c1), "r"(c2), "r"(bar) : "memory");
}
static void make_map_x3(CUtensorMap* m, const void* base, int rows, int cols, int box_rows, int xg) {   // v482: x as [chunk][row][64]
cuuint64_t dims[3] = {64, (cuuint64_t)rows, (cuuint64_t)(cols / 64)};
cuuint64_t strides[2] = {(cuuint64_t)cols * 2, 128};
cuuint32_t box[3] = {64, (cuuint32_t)box_rows, (cuuint32_t)xg};
cuuint32_t estr[3] = {1, 1, 1};
CUresult r = get_encode()(m, CU_TENSOR_MAP_DATA_TYPE_BFLOAT16, 3, const_cast<void*>(base), dims, strides, box, estr,
CU_TENSOR_MAP_INTERLEAVE_NONE, CU_TENSOR_MAP_SWIZZLE_128B, CU_TENSOR_MAP_L2_PROMOTION_L2_256B,
CU_TENSOR_MAP_FLOAT_OOB_FILL_NONE);
TORCH_CHECK(r == CUDA_SUCCESS, "cuTensorMapEncodeTiled (x3) failed ", (int)r);
}
""" + _anchor)
# templates (kernel + launcher)
rep("template <int TN, int S, bool MS = false>\n", "template <int TN, int S, bool MS = false, bool XU = false>\n", 2)
rep("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk,",
    "wgemmc_kernel(const __grid_constant__ CUtensorMap xmap, const __grid_constant__ CUtensorMap xmap3, const unsigned char* __restrict__ wpk,")
A = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
B = s.index("static void wgemmc_launch(", A)
W = (A, B)
rep("""constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
constexpr int STG = CT_SLOT + BBYTES;
unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
uint64_t* full = (uint64_t*)(smem + S * STG);
uint64_t* empty = full + S;
uint64_t* wfull = empty + S;
unsigned char* fl = (unsigned char*)(wfull + S);
""", """constexpr int BBYTES = ((TN * 128 + 1023) / 1024) * 1024;
constexpr int STG = CT_SLOT + (XU ? 0 : BBYTES);
constexpr int XG = 4, XSL = 48;   // v482 XUP: chunks per x copy, x slots
unsigned char* smem = (unsigned char*)(((uintptr_t)smem_raw + 1023) & ~(uintptr_t)1023);
unsigned char* xbuf = smem + S * STG;
uint64_t* full = (uint64_t*)(xbuf + (XU ? XSL * BBYTES : 0));
uint64_t* empty = full + S;
uint64_t* wfull = empty + S;
uint64_t* xfb = wfull + S;
unsigned char* fl = (unsigned char*)(wfull + S) + (XU ? 16 : 0);
""", where=W)
B = s.index("static void wgemmc_launch(", A); W = (A, B)
rep("""const int nr = r1 - r0, nu = nr + u1 - u0;
auto unit = [&](int i) -> int { return i < nr ? UP + r0 + i : u0 + i - nr; };
""", """const int nr = r1 - r0, nu = nr + u1 - u0;
auto unit = [&](int i) -> int { return i < nr ? UP + r0 + i : u0 + i - nr; };
const int xkb_ = u0 % KC, xn1_ = XU ? min(nu, KC - xkb_) : 0, xb2_ = ((xn1_ + XG - 1) / XG) * XG;   // v482 (XU: nr == 0)
auto xslot = [&](int i) -> int { return i < xn1_ ? i : xb2_ + i - xn1_; };
""", where=W)
B = s.index("static void wgemmc_launch(", A); W = (A, B)
rep("mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);\n",
    "mbar_init(smem_u32(fl), 1); mbar_init(smem_u32(fl + 8), 1);\nif constexpr (XU) mbar_init(smem_u32(xfb), 1);\n", where=W)
B = s.index("static void wgemmc_launch(", A); W = (A, B)
rep("mbar_expect_tx(fb, CT_BYTES + TN * 128);", "mbar_expect_tx(fb, CT_BYTES + (XU ? 0 : TN * 128));", 3, where=W)
B = s.index("static void wgemmc_launch(", A); W = (A, B)
rep("for (int i = nw0; i < npre; i++) mbar_expect_tx(smem_u32(&full[i]), CT_BYTES + TN * 128);",
    "for (int i = nw0; i < npre; i++) mbar_expect_tx(smem_u32(&full[i]), CT_BYTES + (XU ? 0 : TN * 128));", where=W)
B = s.index("static void wgemmc_launch(", A); W = (A, B)
rep("""if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);
""", """if (pcap)
for (int i = 0; i < nw0; i++) { if constexpr (XU) mbar_arrive_cta(smem_u32(&full[i])); else mbar_expect_tx(smem_u32(&full[i]), TN * 128); }
if constexpr (XU) {   // v482: the CTA's x range in XG-chunk 3D copies (chunks xkb_.., then the wrapped rest at slot xb2_)
const int nc1 = (xn1_ + XG - 1) / XG, nc2 = (nu - xn1_ + XG - 1) / XG;
mbar_expect_tx(smem_u32(xfb), (uint32_t)((nc1 + nc2) * XG * TN * 128));
for (int c = 0; c < nc1; c++) tma_3d(smem_u32(xbuf + c * XG * BBYTES), &xmap3, 0, 0, xkb_ + c * XG, smem_u32(xfb));
for (int c = 0; c < nc2; c++) tma_3d(smem_u32(xbuf + (xb2_ + c * XG) * BBYTES), &xmap3, 0, 0, c * XG, smem_u32(xfb));
}
""", where=W)
B = s.index("static void wgemmc_launch(", A); W = (A, B)
rep("""for (int i = 0; i < npre; i++) {
const int u = unit(i), kc = u % KC;
tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));
}""", """if constexpr (!XU) for (int i = 0; i < npre; i++) {
const int u = unit(i), kc = u % KC;
tma_2d(smem_u32(smem + i * STG + CT_SLOT), &xmap, kc * 64, 0, smem_u32(&full[i]));
}""", 2, where=W)
B = s.index("static void wgemmc_launch(", A); W = (A, B)
rep("tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);",
    "if constexpr (!XU) tma_2d(smem_u32(smem + slot * STG + CT_SLOT), &xmap, kc * 64, 0, fb);", where=W)
B = s.index("static void wgemmc_launch(", A); W = (A, B)
rep("PDL_WAIT();\nconst bool er_ = (prew >> 21) & 1;", "PDL_WAIT();\nif constexpr (XU) mbar_wait(smem_u32(xfb), 0);   // v482\nconst bool er_ = (prew >> 21) & 1;", where=W)
B = s.index("static void wgemmc_launch(", A); W = (A, B)
rep("const uint32_t ba = smem_u32(ta + CT_SLOT), bb = smem_u32(tb + CT_SLOT);",
    "const uint32_t ba = XU ? smem_u32(xbuf) + (uint32_t)(xslot(ii) * BBYTES) : smem_u32(ta + CT_SLOT), bb = XU ? smem_u32(xbuf) + (uint32_t)(xslot(ii + 1) * BBYTES) : smem_u32(tb + CT_SLOT);", where=W)
B = s.index("static void wgemmc_launch(", A); W = (A, B)
rep("const uint32_t ba = smem_u32(ta + CT_SLOT);\n", "const uint32_t ba = XU ? smem_u32(xbuf) + (uint32_t)(xslot(ii) * BBYTES) : smem_u32(ta + CT_SLOT);\n", where=W)
B = s.index("static void wgemmc_launch(", A); W = (A, B)
rep("const uint32_t b0 = smem_u32(tp + CT_SLOT);\n", "const uint32_t b0 = XU ? smem_u32(xbuf) + (uint32_t)(xslot(ii) * BBYTES) : smem_u32(tp + CT_SLOT);\n", where=W)
# launcher
rep("""static void wgemmc_launch(const CUtensorMap& xm, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs) {
constexpr int STG = CT_SLOT + ((TN * 128 + 1023) / 1024) * 1024;
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;
auto k = wgemmc_kernel<TN, S, MS>;""", """static void wgemmc_launch(const CUtensorMap& xm, const CUtensorMap& xm3, const unsigned char* wpk, float* o0, float* o1, int T, int N, int K, int N0, int N1,
float4* zp, int zn4, int prew, const int* eo, const int4* es, const __nv_bfloat16* x, int* rs) {
constexpr int BB = ((TN * 128 + 1023) / 1024) * 1024;
constexpr int STG = CT_SLOT + (XU ? 0 : BB);
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024 + (XU ? 48 * BB + 16 : 0);
auto k = wgemmc_kernel<TN, S, MS, XU>;""")
rep("launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs, g_cdr);",
    "launch_pdl(k, dim3(132), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, xm3, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew, eo, es, x, rs, g_cdr);")
# existing launches pass xm as the unused xm3
a2 = s.index("void wgemmc(torch::Tensor wpk")
b2 = s.index("\n}\n", a2)
body = s[a2:b2]
n0 = body.count("(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);")
body = body.replace("(xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);",
                    "(xm, xm, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);")
old_first = "if (TN == 8 && deep_) wgemmc_launch<8, 14>"
assert body.count(old_first) == 1
body = body.replace(old_first, """const bool xu_ = ((prew >> 28) & 1) && TN == 8 && rs == nullptr && ssel == 1 && !deep_ && !((prew >> 20) & 1)
&& ((long)(N / 128) * (K / 64) + 131) / 132 + 6 <= 48 && K % 256 == 0;   // v482 XUP
CUtensorMap xm3;
if (xu_) make_map_x3(&xm3, x.data_ptr(), T, K, TN, 4);
if (xu_) wgemmc_launch<8, 8, false, true>(xm, xm3, wp, o0, o1, T, (int)N, K, (int)N0, (int)N1, zp, zn4, (int)prew, eo, es, xr, rs);
else """ + old_first)
s = s[:a2] + body + s[b2:]
print("launch sites patched:", n0)
# python knob
old_py = " | ((_PPF & 15) << 24)"
assert s.count(old_py) == 1
s = s.replace(old_py, old_py + " | ((1 << 28) if (_XUP and T <= 8) else 0)")
j = s.index("\n_PPF = int(")
j = s.index("\n", j + 1)
s = s[:j + 1] + '_XUP = int(os.environ.get("MUSE_XUP", "0"))   # v482: pooler x range up front at T <= 8 (one TMA copy per ring stage)\n' + s[j + 1:]
open(out_f, "w").write(s)
print(out_f, len(s.encode()))
