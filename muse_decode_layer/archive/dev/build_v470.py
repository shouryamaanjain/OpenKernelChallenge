"""v470 OPAIR: wgemm's (non-z-mode: the T <= 32 o-proj, the plain T <= 8 unpooler) consumer warpgroups process ring
stages in pairs (both full-waits, 8 SS wgmmas in one commit group, release every stage before the current group after
wait_group 1): halves the per-stage wait / commit / release protocol in the post-attention o-proj, whose weights are
already in shared memory (stages complete ~0.3 us apart, latency-bound; DACC showed the MMA chain is not the limit).
cdr bit 3 (8) per call (wgemm's prew is full), knob _OPAIR. usage: python dev/build_v470.py in.py out.py"""
import sys
src_f, out_f = sys.argv[1:3]
s = open(src_f).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep("""int i = 0;
for (int u = u0; u < u1;) {
const int rb = u / KC;
const int seg_end = min(u1, (rb + 1) * KC);
const int i0 = i;
for (; u < seg_end; ++u, ++i) {
const int slot = i % S;
if (pcap && i < nw0_) mbar_wait(smem_u32(&wfull[i]), 0);
mbar_wait(smem_u32(&full[slot]), (i / S) & 1);
const uint32_t a0 = smem_u32(smem + slot * STG) + wg * 64 * 128;
const uint32_t b0 = smem_u32(smem + slot * STG + ABYTES);
wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));
wg_commit();
wg_wait<1>();
if (i > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}
wg_wait<0>();
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
""", """int i = 0;
const bool opr_ = !zm && (cdr & 8);   // v470 OPAIR
for (int u = u0; u < u1;) {
const int rb = u / KC;
const int seg_end = min(u1, (rb + 1) * KC);
const int i0 = i;
if (opr_) {
int rel = i0;
for (; u < seg_end;) {
const int two = u + 1 < seg_end ? 2 : 1;
const int sa = i % S, sb = (i + 1) % S;
if (pcap && i < nw0_) mbar_wait(smem_u32(&wfull[i]), 0);
mbar_wait(smem_u32(&full[sa]), (i / S) & 1);
if (two == 2) {
if (pcap && i + 1 < nw0_) mbar_wait(smem_u32(&wfull[i + 1]), 0);
mbar_wait(smem_u32(&full[sb]), ((i + 1) / S) & 1);
}
const uint32_t aa = smem_u32(smem + sa * STG) + wg * 64 * 128, ba = smem_u32(smem + sa * STG + ABYTES);
const uint32_t ab = smem_u32(smem + sb * STG) + wg * 64 * 128, bb = smem_u32(smem + sb * STG + ABYTES);
wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(aa + k * 32), make_desc_k(ba + k * 32));
if (two == 2) {
#pragma unroll
for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(ab + k * 32), make_desc_k(bb + k * 32));
}
wg_commit();
wg_wait<1>();
if ((tid & 127) == 0) for (int r = rel; r < i; r++) mbar_arrive_cta(smem_u32(&empty[r % S]));
rel = i;
u += two; i += two;
}
wg_wait<0>();
if ((tid & 127) == 0) for (int r = rel; r < i; r++) mbar_arrive_cta(smem_u32(&empty[r % S]));
} else {
for (; u < seg_end; ++u, ++i) {
const int slot = i % S;
if (pcap && i < nw0_) mbar_wait(smem_u32(&wfull[i]), 0);
mbar_wait(smem_u32(&full[slot]), (i / S) & 1);
const uint32_t a0 = smem_u32(smem + slot * STG) + wg * 64 * 128;
const uint32_t b0 = smem_u32(smem + slot * STG + ABYTES);
wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));
wg_commit();
wg_wait<1>();
if (i > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}
wg_wait<0>();
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}
""")
rep("""    ext.cdr_set((_CDR if data["config"]["tokens"] >= _CDR_MINT else 0) | ((_UNPACE & 3) << 1))""",
    """    ext.cdr_set((_CDR if data["config"]["tokens"] >= _CDR_MINT else 0) | ((_UNPACE & 3) << 1) | (8 if (_OPAIR and data["config"]["tokens"] <= _OPAIR) else 0))""")
i_ = s.index('_UNPACE = int(os.environ.get("MUSE_UNPACE", "2"))')
j_ = s.index("\n", i_)
s = s[:j_ + 1] + '_OPAIR = int(os.environ.get("MUSE_OPAIR", "0"))   # v470: o-proj / plain unpooler (wgemm) stages in pairs for T <= this\n' + s[j_ + 1:]
open(out_f, "w").write(s)
compile(s, out_f, "exec")
print("wrote", out_f, len(s.encode()))
