"""v448 UNPACE: the paced pre-wait weight prefetch (pdec mode: the drain warp issues the pre-wait tiles with at most pcap in
flight, so the predecessor's latency-critical loads are not queued behind them) stops pacing once the producer's PDL wait
returns: the pre-wait tiles are claimed through a shared counter, the producer sets an unpace flag after its wait and claims /
issues every remaining tile at once (after the activation tiles), and the drain warp's pacing wait gives up when the flag is
set. wgemm (o-proj T <= 8) and wgemmc (pooler T <= _PC8T). The CDR switch becomes bit 0 of the kernels' cdr word, UNPACE
bit 1 (knob _UNPACE).  usage: python dev/build_v448.py in.py out.py"""
import sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:110])
    s = s.replace(old, new)


# helper: try_wait once (bounded by the hardware time window), returns completion
rep("template <int TN> DEV void fl_last(", """DEV bool mbar_try1(uint32_t bar, uint32_t phase) {   // v448
uint32_t ok;
asm volatile("{\\n.reg .pred P1;\\nmbarrier.try_wait.parity.shared::cta.b64 P1, [%1], %2;\\nselp.u32 %0, 1, 0, P1;\\n}\\n" : "=r"(ok) : "r"(bar), "r"(phase) : "memory");
return ok != 0;
}
template <int TN> DEV void fl_last(""")
# ---- wgemm
rep("""constexpr bool zm = ZM;
if (tid == 0) {
for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), zm ? 2 : 1);""", """constexpr bool zm = ZM;
__shared__ int s_unp[2];   // v448: [0] next pre-wait tile to claim, [1] unpace flag
if (tid == 0) {
s_unp[0] = 0; s_unp[1] = 0;
for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), zm ? 2 : 1);""")
rep("""if (pdec && lane == 0) {
for (int i = 0; i < nw0_; i++) {
if (i >= pcap) mbar_wait(smem_u32(&wfull[i - pcap]), 0);
const uint32_t wb = smem_u32(&wfull[i]);
mbar_expect_tx(wb, ABYTES);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, wb);
}
}""", """if (pdec && lane == 0) {
for (;;) {
const int i = atomicAdd(&s_unp[0], 1);
if (i >= nw0_) break;
if (i >= pcap) { const uint32_t pb = smem_u32(&wfull[i - pcap]); while (!mbar_try1(pb, 0) && !*(volatile int*)&s_unp[1]) {} }
const uint32_t wb = smem_u32(&wfull[i]);
mbar_expect_tx(wb, ABYTES);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, wb);
}
}""")
rep("""PDL_WAIT();
PDL_TRIGGER();
if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);
if ((prew >> 23) & 1) {   // v421 XFIRST""", """PDL_WAIT();
PDL_TRIGGER();
if (pdec && (cdr & 2)) *(volatile int*)&s_unp[1] = 1;   // v448 UNPACE
if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);
if ((prew >> 23) & 1) {   // v421 XFIRST""")
rep("""for (int i = npre; i < nu; i++) {
const int slot = i % S;
mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
const int u = u0 + i, kc = u % KC;""", """if (pdec && (cdr & 2)) for (;;) {   // v448 UNPACE: the rest of the pre-wait tiles, unpaced
const int i = atomicAdd(&s_unp[0], 1);
if (i >= nw0) break;
const uint32_t wb = smem_u32(&wfull[i]);
mbar_expect_tx(wb, ABYTES);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)(u0 + i) * ABYTES, ABYTES, wb);
}
for (int i = npre; i < nu; i++) {
const int slot = i % S;
mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
const int u = u0 + i, kc = u % KC;""")
rep("- ((cdr && !zm) ? 1 : 0), out0, out1, T, N0, N1, lane, cm);", "- (((cdr & 1) && !zm) ? 1 : 0), out0, out1, T, N0, N1, lane, cm);")
rep("if (cdr && !zm && u >= u1) fl_last<TN>(", "if ((cdr & 1) && !zm && u >= u1) fl_last<TN>(")
# ---- wgemmc
rep("""if (tid == 0) {
for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), MS ? 8 : 2);""", """__shared__ int s_unp[2];   // v448
if (tid == 0) {
s_unp[0] = 0; s_unp[1] = 0;
for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), MS ? 8 : 2);""")
rep("""if (pdec && lane == 0) {
for (int i = 0; i < nw0_; i++) {
if (i >= pcap) mbar_wait(smem_u32(&wfull[i - pcap]), 0);
const uint32_t wb = smem_u32(&wfull[i]);
mbar_expect_tx(wb, CT_BYTES);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, wb);
}
}""", """if (pdec && lane == 0) {
for (;;) {
const int i = atomicAdd(&s_unp[0], 1);
if (i >= nw0_) break;
if (i >= pcap) { const uint32_t pb = smem_u32(&wfull[i - pcap]); while (!mbar_try1(pb, 0) && !*(volatile int*)&s_unp[1]) {} }
const uint32_t wb = smem_u32(&wfull[i]);
mbar_expect_tx(wb, CT_BYTES);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, wb);
}
}""")
rep("""PDL_WAIT();
PDL_TRIGGER();
if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);
if ((prew >> 22) & 1) {   // v421 XFIRST: the x tiles ahead""", """PDL_WAIT();
PDL_TRIGGER();
if (pdec && (cdr & 4)) *(volatile int*)&s_unp[1] = 1;   // v448 UNPACE
if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);
if ((prew >> 22) & 1) {   // v421 XFIRST: the x tiles ahead""")
rep("""for (int i = npre; i < nu; i++) {
const int slot = i % S;
mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
const int u = unit(i), kc = u % KC;""", """if (pdec && (cdr & 4)) for (;;) {   // v448 UNPACE
const int i = atomicAdd(&s_unp[0], 1);
if (i >= nw0) break;
const uint32_t wb = smem_u32(&wfull[i]);
mbar_expect_tx(wb, CT_BYTES);
bulk_g2s(smem_u32(smem + i * STG), wpk + (size_t)unit(i) * CT_GSTRIDE, CT_BYTES, wb);
}
for (int i = npre; i < nu; i++) {
const int slot = i % S;
mbar_wait(smem_u32(&empty[slot]), ((i / S) - 1) & 1);
const int u = unit(i), kc = u % KC;""")
rep("const bool cdr_ = cdr && !rsig;", "const bool cdr_ = (cdr & 1) && !rsig;")
rep("if (cdr && !rsig && u >= ub && ub == last_end) fl_last<TN>(", "if ((cdr & 1) && !rsig && u >= ub && ub == last_end) fl_last<TN>(")
# ---- host knob
rep('    ext.cdr_set(_CDR if data["config"]["tokens"] >= _CDR_MINT else 0)\n',
    '    ext.cdr_set((_CDR if data["config"]["tokens"] >= _CDR_MINT else 0) | ((_UNPACE & 3) << 1))   # v448: bit 1 = UNPACE o-proj (wgemm), bit 2 = pooler (wgemmc)\n')
rep('_CDR = int(os.environ.get("MUSE_CDR", "', '_UNPACE = int(os.environ.get("MUSE_UNPACE", "0"))   # v448: stop pacing the pre-wait prefetch at the PDL wait (1 o-proj, 2 pooler, 3 both)\n_CDR = int(os.environ.get("MUSE_CDR", "')
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
