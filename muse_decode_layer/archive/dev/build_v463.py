"""v463 EU0 (moe8, T = 1 FR + FASTR): the routing warp publishes the cluster's FIRST unit (S.ul[0]) as soon as the top-8
mask is known, and the producer starts on it without waiting for the full tables (TABB): it spins on S.ul[k] as before
(getu). S.ul's UL_PEND init moves before the post-init __syncthreads (no stale-read window). Consumers still wait on TABB.
Host bit 57 (knob _M8EU0). Only when froute && !dryr. usage: python dev/build_v463.py in.py out.py"""
import sys
src_f, out_f = sys.argv[1:3]
s = open(src_f).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


rep("int froute;\nint fastr;\n", "int froute;\nint fastr;\nint eu0;   // v463 EU0\n")
rep("p.cxb = (int)((grid >> 53) & 0x1);", "p.cxb = (int)((grid >> 53) & 0x1);\np.eu0 = (int)((grid >> 57) & 0x1) && p.froute && p.fastr && !p.dryr;")
# the UL_PEND init before the barrier that follows the mbarrier init
rep("""asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
#if defined(M8_FIXED) && defined(M8_PWC)
constexpr bool pw = true;
#else
const bool pw = p.prew2 && p.T <= MAXT && (p.pp == nullptr || p.froute) && p.amax == 0 && p.dynpct == 0;
#endif
if (warp == (pw ? W_RED : 0))
for (int i = lane; i < MAXU; i += 32) S.ul[i] = UL_PEND;
""", """asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
#if defined(M8_FIXED) && defined(M8_PWC)
constexpr bool pw = true;
#else
const bool pw = p.prew2 && p.T <= MAXT && (p.pp == nullptr || p.froute) && p.amax == 0 && p.dynpct == 0;
#endif
if (warp == (pw ? W_RED : 0))
for (int i = lane; i < MAXU; i += 32) S.ul[i] = UL_PEND;
__syncthreads();
""")
# early S.ul[0] right after the local-expert mask
rep("""const unsigned act = __reduce_or_sync(FULL, vl >= 0 ? (1u << vl) : 0u);
if (vl >= 0) { S.tok[vl][0] = (unsigned char)0; S.route[vl][0] = (unsigned short)lane; }""",
"""const unsigned act = __reduce_or_sync(FULL, vl >= 0 ? (1u << vl) : 0u);
if (p.eu0 && lane == 0 && !rdry) {   // v463 EU0: the producer's first unit before the rest of the tables
const int ua = m8_u0(cl, 64 * __popc(act), ncl, p.front), ub = m8_u0(cl + 1, 64 * __popc(act), ncl, p.front);
*reinterpret_cast<volatile int*>(&S.ul[0]) = ub > ua ? (int)(__fns(act, 0, (ua >> 6) + 1) | ((ua & 63) << 8) | (1 << 24)) : UL_END;
}
if (vl >= 0) { S.tok[vl][0] = (unsigned char)0; S.route[vl][0] = (unsigned short)lane; }""")
# producer: skip the TABB wait (getu spins on S.ul[k])
rep("""if (k == 0) {
n = 0;
mbar_wait(bars_s + TABB * 8, 0);
if (p.froute) {""", """if (k == 0) {
n = 0;
if (!p.eu0) mbar_wait(bars_s + TABB * 8, 0);
if (p.froute) {""")
rep("| (_M8FASTR << 56) |", "| (_M8FASTR << 56) | (_M8EU0 << 57) |")
i_ = s.index('_M8FASTR = int(os.environ.get("MUSE_M8FASTR", "1"))')
j_ = s.index("\n", i_)
s = s[:j_ + 1] + '_M8EU0 = int(os.environ.get("MUSE_M8EU0", "0"))   # v463: moe8 producer starts on S.ul[0] before the full tables\n' + s[j_ + 1:]
open(out_f, "w").write(s)
print("wrote", out_f, len(s.encode()))
