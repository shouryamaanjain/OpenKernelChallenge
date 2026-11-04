# XM + explicit ld.shared for the tile words (ct_decode_s), optional XM2 prefetch structure via env XM2=1
import os, importlib.util
def _load(n):
    spec = importlib.util.spec_from_file_location(n, os.path.join(os.path.dirname(os.path.abspath(__file__)), n + ".py"))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m
LDS_FN = r"""
DEV uint4 lds128(uint32_t a) { uint4 v; asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];" : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "r"(a)); return v; }
DEV uint32_t lds32(uint32_t a) { uint32_t v; asm volatile("ld.shared.u32 %0, [%1];" : "=r"(v) : "r"(a)); return v; }
DEV void ct_decode_s(uint32_t tile, int w, int lane, uint32_t (&A)[4][4]) {
const uint4 c0 = lds128(tile + (w * 3 + 0) * 512 + lane * 16);
const uint4 c1 = lds128(tile + (w * 3 + 1) * 512 + lane * 16);
const uint4 cw = lds128(tile + (w * 3 + 2) * 512 + lane * 16);
const uint32_t b4 = lds32(tile + CT_DATA) * 0x01010101u;
const uint32_t lw[8] = {c0.x, c0.y, c0.z, c0.w, c1.x, c1.y, c1.z, c1.w};
const uint32_t cs[4] = {cw.x, cw.y, cw.z, cw.w};
#pragma unroll
for (int s = 0; s < 4; s++) {
const uint32_t C = cs[s];
const uint32_t h0 = ((C & 0x07070707u) + b4) | ((C << 4) & 0x80808080u);
const uint32_t h1 = (((C >> 4) & 0x07070707u) + b4) | (C & 0x80808080u);
A[s][0] = prmt32(lw[2 * s], h0, 0x5140); A[s][1] = prmt32(lw[2 * s], h0, 0x7362);
A[s][2] = prmt32(lw[2 * s + 1], h1, 0x5140); A[s][3] = prmt32(lw[2 * s + 1], h1, 0x7362);
}
}
"""
def patch(cu):
    if int(os.environ.get("XM2", "0")):
        cu = _load("v_xm2").patch(cu)
        a = """r.c0 = *(const uint4*)(tp);
r.c1 = *(const uint4*)(tp + 512);
r.cw = *(const uint4*)(tp + 1024);
r.bb = *(const uint32_t*)(smem + slot * STG + CT_DATA);"""
        assert cu.count(a) == 1
        cu = cu.replace(a, """{ const uint32_t ta = smem_u32(tp); r.c0 = lds128(ta); r.c1 = lds128(ta + 512); r.cw = lds128(ta + 1024);
r.bb = lds32(smem_u32(smem + slot * STG + CT_DATA)); }""")
    else:
        cu = _load("v_xm").patch(cu)
        a = "ct_decode(tp, warp, lane, A);\nconst uint32_t b0 = XU ?"
        assert cu.count(a) == 1
        cu = cu.replace(a, "if constexpr (XU && TN == 8) ct_decode_s(smem_u32(tp), warp, lane, A); else ct_decode(tp, warp, lane, A);\nconst uint32_t b0 = XU ?")
    a = "DEV void tma_3d(uint32_t dst"
    assert cu.count(a) == 1
    return cu.replace(a, LDS_FN + a)
