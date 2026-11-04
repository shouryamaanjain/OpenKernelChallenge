# harness variant SMW: unit ranges indexed by %smid with the architecturally fast SMs (ids 32-43, 78-87, 126, 127)
# weighted (100 + 5 * ((prew >> 24) & 15)) percent; falls back to blockIdx ranges unless %nsmid == gridDim.x.
# Applies to every wgemmc instance in the harness build (harness only).
def rep1(s, a, b):
    assert s.count(a) == 1, (s.count(a), a[:80])
    return s.replace(a, b)


def patch(cu):
    old = """const int r0 = (int)((long)UR * blockIdx.x / gridDim.x), r1 = (int)((long)UR * (blockIdx.x + 1) / gridDim.x);
const int u0 = (int)((long)UP * blockIdx.x / gridDim.x), u1 = (int)((long)UP * (blockIdx.x + 1) / gridDim.x);"""
    new = """int rk_ = (int)blockIdx.x; long wf_ = 100, nf_ = 0, nf1_ = 0;
{
unsigned sm_, ns_; asm volatile("mov.u32 %0, %%smid;" : "=r"(sm_)); asm volatile("mov.u32 %0, %%nsmid;" : "=r"(ns_));
if (((prew >> 24) & 15) && ns_ == gridDim.x && gridDim.x == 132) {
rk_ = (int)sm_; wf_ = 100 + 5 * ((prew >> 24) & 15);
auto nfc = [](int s) -> long { return min(max(s - 32, 0), 12) + min(max(s - 78, 0), 10) + min(max(s - 126, 0), 2); };
nf_ = nfc(rk_); nf1_ = nfc(rk_ + 1);
}
}
const long tw_ = (long)gridDim.x * 100 + (wf_ - 100) * (wf_ > 100 ? 24 : 0);
const long p0_ = (long)rk_ * 100 + nf_ * (wf_ - 100), p1_ = (long)(rk_ + 1) * 100 + nf1_ * (wf_ - 100);
const int r0 = (int)((long)UR * p0_ / tw_), r1 = (int)((long)UR * p1_ / tw_);
const int u0 = (int)((long)UP * p0_ / tw_), u1 = (int)((long)UP * p1_ / tw_);"""
    return rep1(cu, old, new)
