"""v452 DACC: plain wgemm (o-proj, T <= 8 unpooler) accumulates odd stages into a second register set and adds it at the
segment end, halving the dependent wgmma accumulation chain of the post-wait consumer loop (all weights are local by then).
Runtime switch: bit 3 of the kernels' cdr word (knob _DACC).  usage: python dev/build_v452.py in.py out.py"""
import sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)


rep("""PDL_WAIT();
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];
#pragma unroll
for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
int nf = 0;
auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
int i = 0;
for (int u = u0; u < u1;) {""", """PDL_WAIT();
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2], d2[TN / 2];   // v452 DACC: odd stages into d2
#pragma unroll
for (int j = 0; j < TN / 2; j++) { d[j] = 0.f; d2[j] = 0.f; }
const bool dacc = (cdr & 8) != 0;
int nf = 0;
auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
int i = 0;
for (int u = u0; u < u1;) {""")
rep("""wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));
wg_commit();
wg_wait<1>();
if (i > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}
wg_wait<0>();
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
if ((cdr & 1) && !zm && u >= u1) fl_last<TN>(""", """wg_fence();
if (dacc && (i & 1)) {
#pragma unroll
for (int k = 0; k < 4; k++) WGS<TN>::mma(d2, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));
} else {
#pragma unroll
for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));
}
wg_commit();
wg_wait<1>();
if (i > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
}
wg_wait<0>();
if (dacc) {
#pragma unroll
for (int j = 0; j < TN / 2; j++) { d[j] += d2[j]; d2[j] = 0.f; }
}
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
if ((cdr & 1) && !zm && u >= u1) fl_last<TN>(""")
rep("| ((_UNPACE & 3) << 1))   # v448", "| ((_UNPACE & 3) << 1) | ((_DACC & 1) << 3))   # v452: bit 3 = DACC; v448")
rep('_UNPACE = int(os.environ.get("MUSE_UNPACE", ', '_DACC = int(os.environ.get("MUSE_DACC", "0"))   # v452: dual wgmma accumulators in the plain wgemm\n_UNPACE = int(os.environ.get("MUSE_UNPACE", ')
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
