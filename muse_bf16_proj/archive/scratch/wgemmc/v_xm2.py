# harness variant XM2: XU/TN=8 consumer rewritten: per-warp mma.sync, 4 accumulator sets, per-warp slot release
# (empty count 8), and the next unit's smem loads (tile words + x ldmatrix) issued before the current unit's decode.
import os
PF = int(os.environ.get("XM2_PF", "1"))


def rep1(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:80])
    return s.replace(a, b)


XM_BLOCK = r"""
if constexpr (XU && TN == 8) {
float dk[4][4];
#pragma unroll
for (int s = 0; s < 4; s++) { dk[s][0] = 0.f; dk[s][1] = 0.f; dk[s][2] = 0.f; dk[s][3] = 0.f; }
const uint32_t xm_off = (uint32_t)((lane & 7) * 128), xm_c0 = (uint32_t)((((lane >> 3)) ^ (lane & 7)) << 4),
               xm_c1 = (uint32_t)((((lane >> 3) + 4) ^ (lane & 7)) << 4);
const uint32_t xb0 = smem_u32(xbuf) + xm_off;
const unsigned char* wbase = smem + warp * 1536 + lane * 16;
struct XU8 { uint4 c0, c1, cw; uint32_t bb; uint32_t q[8]; };
auto ldu = [&](int ii, XU8& r) {
const int slot = ii % S;
if (pcap && ii < nw0_) mbar_wait(smem_u32(&wfull[ii]), 0);
mbar_wait(smem_u32(&full[slot]), (ii / S) & 1);
const unsigned char* tp = wbase + slot * STG;
r.c0 = *(const uint4*)(tp);
r.c1 = *(const uint4*)(tp + 512);
r.cw = *(const uint4*)(tp + 1024);
r.bb = *(const uint32_t*)(smem + slot * STG + CT_DATA);
const uint32_t b0 = xb0 + (uint32_t)(xslot(ii) * BBYTES);
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
: "=r"(r.q[0]), "=r"(r.q[1]), "=r"(r.q[2]), "=r"(r.q[3]) : "r"(b0 + xm_c0));
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
: "=r"(r.q[4]), "=r"(r.q[5]), "=r"(r.q[6]), "=r"(r.q[7]) : "r"(b0 + xm_c1));
};
auto mmu = [&](int ii, const XU8& r) {
const uint32_t b4 = r.bb * 0x01010101u;
const uint32_t lw[8] = {r.c0.x, r.c0.y, r.c0.z, r.c0.w, r.c1.x, r.c1.y, r.c1.z, r.c1.w};
const uint32_t cs[4] = {r.cw.x, r.cw.y, r.cw.z, r.cw.w};
#pragma unroll
for (int s = 0; s < 4; s++) {
const uint32_t C = cs[s];
const uint32_t h0 = ((C & 0x07070707u) + b4) | ((C << 4) & 0x80808080u);
const uint32_t h1 = (((C >> 4) & 0x07070707u) + b4) | (C & 0x80808080u);
mma16816(dk[s], make_uint4(prmt32(lw[2 * s], h0, 0x5140), prmt32(lw[2 * s], h0, 0x7362), prmt32(lw[2 * s + 1], h1, 0x5140),
prmt32(lw[2 * s + 1], h1, 0x7362)), r.q[2 * s], r.q[2 * s + 1]);
}
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&empty[ii % S]));
};
auto xsum = [&]() {
#pragma unroll
for (int j = 0; j < 4; j++) { d[j] = (dk[0][j] + dk[1][j]) + (dk[2][j] + dk[3][j]); dk[0][j] = 0.f; dk[1][j] = 0.f; dk[2][j] = 0.f; dk[3][j] = 0.f; }
};
int i = 0;
const int last_end = u1 > u0 ? u1 : UP + r1;
XU8 P, Q;
auto run_xm = [&](int ua, int ub) {
for (int u = ua; u < ub;) {
const int rb = u / KC;
const int seg_end = min(ub, (rb + 1) * KC);
#if XM2_PF
ldu(i, P);
for (; u + 1 < seg_end; u += 2, i += 2) {
ldu(i + 1, Q);
mmu(i, P);
if (u + 2 < seg_end) ldu(i + 2, P);
mmu(i + 1, Q);
}
if (u < seg_end) { mmu(i, P); ++u; ++i; }
#else
for (; u < seg_end; ++u, ++i) { ldu(i, P); mmu(i, P); }
#endif
xsum();
if ((cdr & 1) && !rsig && u >= ub && ub == last_end) fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1);
else flush(rb);
}
};
run_xm(UP + r0, UP + r1);
run_xm(u0, u1);
} else {
"""


def patch(cu):
    cu = rep1(cu, "mbar_init(smem_u32(&empty[i]), MS ? 8 : 2);", "mbar_init(smem_u32(&empty[i]), (MS || XU) ? 8 : 2);")
    cu = rep1(cu, """int i = 0;
const int last_end = u1 > u0 ? u1 : UP + r1;
auto run = [&](int ua, int ub) {""", XM_BLOCK.replace("XM2_PF", str(PF)) + """int i = 0;
const int last_end = u1 > u0 ? u1 : UP + r1;
auto run = [&](int ua, int ub) {""")
    cu = rep1(cu, """run(UP + r0, UP + r1);
run(u0, u1);
}""", """run(UP + r0, UP + r1);
run(u0, u1);
}
}""")
    return cu
