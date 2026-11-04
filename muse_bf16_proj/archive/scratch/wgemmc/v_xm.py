# harness variant XM: the XU instance's consumer uses per-warp mma.sync m16n8k16 (A = decoded CT fragments, B = x
# fragments via ldmatrix from xbuf), 4 independent accumulator sets, per-warp slot release (empty count 8).
def rep1(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:80])
    return s.replace(a, b)


def patch(cu):
    cu = rep1(cu, "mbar_init(smem_u32(&empty[i]), MS ? 8 : 2);", "mbar_init(smem_u32(&empty[i]), (MS || XU) ? 8 : 2);")
    # accumulators
    cu = rep1(cu, """const bool er_ = (prew >> 21) & 1;
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];
#pragma unroll
for (int j = 0; j < TN / 2; j++) d[j] = 0.f;""", """const bool er_ = (prew >> 21) & 1;
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];
#pragma unroll
for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
float dk[4][4];
#pragma unroll
for (int s = 0; s < 4; s++) { dk[s][0] = 0.f; dk[s][1] = 0.f; dk[s][2] = 0.f; dk[s][3] = 0.f; }
const uint32_t xm_off = (uint32_t)((lane & 7) * 128), xm_c0 = (uint32_t)((((lane >> 3)) ^ (lane & 7)) << 4),
               xm_c1 = (uint32_t)((((lane >> 3) + 4) ^ (lane & 7)) << 4);""")
    cu = rep1(cu, """auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
uint32_t A0[4][4], A1[4][4];""", """auto xm_sum = [&]() {
if constexpr (XU && TN == 8) {
#pragma unroll
for (int j = 0; j < 4; j++) { d[j] = (dk[0][j] + dk[1][j]) + (dk[2][j] + dk[3][j]); dk[0][j] = 0.f; dk[1][j] = 0.f; dk[2][j] = 0.f; dk[3][j] = 0.f; }
}
};
auto flush = [&](int rb) { xm_sum(); fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
uint32_t A0[4][4], A1[4][4];""")
    cu = rep1(cu, """} else {
wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));
wg_commit();
if (er_) {""", """} else if constexpr (XU && TN == 8) {
uint32_t q[8];
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
: "=r"(q[0]), "=r"(q[1]), "=r"(q[2]), "=r"(q[3]) : "r"(b0 + xm_off + xm_c0));
asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0, %1, %2, %3}, [%4];"
: "=r"(q[4]), "=r"(q[5]), "=r"(q[6]), "=r"(q[7]) : "r"(b0 + xm_off + xm_c1));
#pragma unroll
for (int s = 0; s < 4; s++) mma16816(dk[s], make_uint4(A[s][0], A[s][1], A[s][2], A[s][3]), q[2 * s], q[2 * s + 1]);
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&empty[slot]));
} else {
wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));
wg_commit();
if (er_) {""")
    cu = rep1(cu, """if constexpr (!MS) {
wg_wait<0>();
if (!er_ && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}""", """if constexpr (XU && TN == 8) {
} else if constexpr (!MS) {
wg_wait<0>();
if (!er_ && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}""")
    # fl_last path also needs the summed accumulators
    cu = rep1(cu, "if ((cdr & 1) && !rsig && u >= ub && ub == last_end) fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1);",
              "if ((cdr & 1) && !rsig && u >= ub && ub == last_end) { xm_sum(); fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1); }")
    return cu
