# harness variant XN: the MS (mma.sync, x in the ring slot) consumer with XM's changes: explicit ld.shared decode,
# independent accumulators per k16 step (no dependent HMMA chains), own-slot release right after the unit's HMMAs.
import os
NSET = int(os.environ.get("XN_SETS", "4"))   # accumulator sets per n-tile (1 = like MS, 2, 4)


def rep1(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:80])
    return s.replace(a, b)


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
    cu = rep1(cu, "DEV void tma_3d(uint32_t dst", LDS_FN + "DEV void tma_3d(uint32_t dst")
    # accumulator sets
    cu = rep1(cu, """auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
uint32_t A0[4][4], A1[4][4];""", """constexpr int NS = %d;
float dn[NS][TN / 2];
#pragma unroll
for (int s = 0; s < NS; s++)
#pragma unroll
for (int j = 0; j < TN / 2; j++) dn[s][j] = 0.f;
auto xn_sum = [&]() {
if constexpr (MS) {
#pragma unroll
for (int j = 0; j < TN / 2; j++) { float t = 0.f;
#pragma unroll
for (int s = 0; s < NS; s++) { t += dn[s][j]; dn[s][j] = 0.f; }
d[j] = t; }
}
};
auto flush = [&](int rb) { xn_sum(); fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
uint32_t A0[4][4], A1[4][4];""" % NSET)
    cu = rep1(cu, """const unsigned char* tp = smem + slot * STG;
ct_decode(tp, warp, lane, A);""", """const unsigned char* tp = smem + slot * STG;
if constexpr (MS) ct_decode_s(smem_u32(tp), warp, lane, A); else ct_decode(tp, warp, lane, A);""")
    cu = rep1(cu, """mma16816(&d[j * 4], a, q0, q1);
if (j + 1 < TN / 8) mma16816(&d[(j + 1) * 4], a, q2, q3);
}
}
__syncwarp();
if (ii > i0 && lane == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));""", """mma16816(&dn[k %% NS][j * 4], a, q0, q1);
if (j + 1 < TN / 8) mma16816(&dn[k %% NS][(j + 1) * 4], a, q2, q3);
}
}
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&empty[slot]));""".replace("%%", "%"))
    cu = rep1(cu, """} else {
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}""", """} else {
}""")
    cu = rep1(cu, "if ((cdr & 1) && !rsig && u >= ub && ub == last_end) fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1);",
              "if ((cdr & 1) && !rsig && u >= ub && ub == last_end) { xn_sum(); fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1); }")
    return cu
