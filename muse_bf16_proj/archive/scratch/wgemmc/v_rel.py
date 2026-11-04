# harness variant: XU instance releases each slot right after its tile is in registers (per-warp arrive after
# wgmma.fence, empty count 8) and keeps one wgmma group in flight (wait<1>) instead of waiting for it.
def rep1(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:80])
    return s.replace(a, b)


def patch(cu):
    cu = rep1(cu, "mbar_init(smem_u32(&empty[i]), MS ? 8 : 2);", "mbar_init(smem_u32(&empty[i]), (MS || XU) ? 8 : 2);")
    cu = rep1(cu, """} else {
wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));
wg_commit();
if (er_) {""", """} else if constexpr (XU) {
wg_fence();
if (lane == 0) mbar_arrive_cta(smem_u32(&empty[slot]));
#pragma unroll
for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));
wg_commit();
wg_wait<1>();
} else {
wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));
wg_commit();
if (er_) {""")
    cu = rep1(cu, """if constexpr (!MS) {
wg_wait<0>();
if (!er_ && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}""", """if constexpr (XU) {
wg_wait<0>();
} else if constexpr (!MS) {
wg_wait<0>();
if (!er_ && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}""")
    return cu
