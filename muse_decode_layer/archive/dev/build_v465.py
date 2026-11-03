"""v465 PAIR: wgemmc's (non-MS) consumer warpgroups process ring stages in pairs: both full-waits, two ct_decodes the
compiler can interleave, 8 wgmmas in one commit group; slots are released for every stage before the current group after
wait_group 1 (and all remaining after the segment's wait_group 0). Doubles the decode ILP where the stream is
consumer-bound (the kernel tail after the last stages land). prew bit 23 (free in wgemmc), knob _PPAIR.
usage: python dev/build_v465.py in.py out.py"""
import sys
src_f, out_f = sys.argv[1:3]
s = open(src_f).read()


def rep_k(old, new):   # only inside wgemmc_kernel's body
    global s
    a = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
    b = s.index("static void wgemmc_launch(", a)
    body = s[a:b]
    assert body.count(old) == 1, (body.count(old), old[:120])
    s = s[:a] + body.replace(old, new) + s[b:]


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep_k("""uint32_t A0[4][4], A1[4][4];
auto step = [&](uint32_t (&A)[4][4], int ii, int i0) {""", """uint32_t A0[4][4], A1[4][4];
const bool pr_ = !MS && ((prew >> 23) & 1);   // v465 PAIR
auto step2 = [&](int ii, int& rel) {   // v465: stages ii, ii + 1 in one wgmma group
const int sa = ii % S, sb = (ii + 1) % S;
if (pcap && ii < nw0_) mbar_wait(smem_u32(&wfull[ii]), 0);
mbar_wait(smem_u32(&full[sa]), (ii / S) & 1);
if (pcap && ii + 1 < nw0_) mbar_wait(smem_u32(&wfull[ii + 1]), 0);
mbar_wait(smem_u32(&full[sb]), ((ii + 1) / S) & 1);
const unsigned char* ta = smem + sa * STG;
const unsigned char* tb = smem + sb * STG;
ct_decode(ta, warp, lane, A0);
ct_decode(tb, warp, lane, A1);
const uint32_t ba = smem_u32(ta + CT_SLOT), bb = smem_u32(tb + CT_SLOT);
wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A0[k], make_desc_k(ba + k * 32));
#pragma unroll
for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A1[k], make_desc_k(bb + k * 32));
wg_commit();
wg_wait<1>();
if ((tid & 127) == 0) for (int r = rel; r < ii; r++) mbar_arrive_cta(smem_u32(&empty[r % S]));
rel = ii;
};
auto step1p = [&](int ii, int& rel) {   // v465: a trailing single stage in pair mode
const int sa = ii % S;
if (pcap && ii < nw0_) mbar_wait(smem_u32(&wfull[ii]), 0);
mbar_wait(smem_u32(&full[sa]), (ii / S) & 1);
const unsigned char* ta = smem + sa * STG;
ct_decode(ta, warp, lane, A0);
const uint32_t ba = smem_u32(ta + CT_SLOT);
wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A0[k], make_desc_k(ba + k * 32));
wg_commit();
wg_wait<1>();
if ((tid & 127) == 0) for (int r = rel; r < ii; r++) mbar_arrive_cta(smem_u32(&empty[r % S]));
rel = ii;
};
auto step = [&](uint32_t (&A)[4][4], int ii, int i0) {""")
rep_k("""const int i0 = i;
for (; u + 1 < seg_end; u += 2, i += 2) { step(A0, i, i0); step(A1, i + 1, i0); }
if (u < seg_end) { step(A0, i, i0); ++u; ++i; }
if constexpr (!MS) {""", """const int i0 = i;
if (pr_) {   // v465 PAIR
int rel = i0;
for (; u + 1 < seg_end; u += 2, i += 2) step2(i, rel);
if (u < seg_end) { step1p(i, rel); ++u; ++i; }
wg_wait<0>();
if ((tid & 127) == 0) for (int r = rel; r < i; r++) mbar_arrive_cta(smem_u32(&empty[r % S]));
} else {
for (; u + 1 < seg_end; u += 2, i += 2) { step(A0, i, i0); step(A1, i + 1, i0); }
if (u < seg_end) { step(A0, i, i0); ++u; ++i; }
if constexpr (!MS) {""")
rep_k("""} else {
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}
if ((cdr & 1) && !rsig && u >= ub && ub == last_end)""", """} else {
__syncwarp();
if (lane == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}
}
if ((cdr & 1) && !rsig && u >= ub && ub == last_end)""")
rep("""| ((_WCMS if T > 8 else 0) << 20) | (_XFIRST_C << 22), rfl[:1] if ert else st["nozi"])""",
    """| ((_WCMS if T > 8 else 0) << 20) | (_XFIRST_C << 22) | ((1 << 23) if (_PPAIR and T <= _PPAIR) else 0), rfl[:1] if ert else st["nozi"])""")
i_ = s.index('_PSS = int(os.environ.get("MUSE_PSS", "1"))')
j_ = s.index("\n", i_)
s = s[:j_ + 1] + '_PPAIR = int(os.environ.get("MUSE_PPAIR", "0"))   # v465: pooler consumers process ring stages in pairs for T <= this\n' + s[j_ + 1:]
open(out_f, "w").write(s)
print("wrote", out_f, len(s.encode()))
