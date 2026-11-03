"""v464 PER (pooler early release): wgemmc's consumer warpgroups wait for their OWN stage's wgmma (wait_group 0) and
release that ring slot at once, instead of releasing the previous stage's slot after the next stage's MMA issue
(wait_group 1): each slot's hold time drops by ~one stage of consumer time (~0.3 us), so the producer refills sooner.
prew bit 21 (free in wgemmc), knob _PER (T <= GEMV_MAX_T). usage: python dev/build_v464.py in.py out.py"""
import sys
src_f, out_f = sys.argv[1:3]
s = open(src_f).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:120])
    s = s.replace(old, new)


def rep_k(old, new):   # only inside wgemmc_kernel's body
    global s
    a = s.index("wgemmc_kernel(const __grid_constant__ CUtensorMap xmap")
    b = s.index("static void wgemmc_launch(", a)
    body = s[a:b]
    assert body.count(old) == 1, (body.count(old), old[:120])
    s = s[:a] + body.replace(old, new) + s[b:]


rep_k("""PDL_WAIT();
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];""", """PDL_WAIT();
const bool er_ = (prew >> 21) & 1;   // v464 PER: release each ring slot right after its own wgmma group
const int wg = warp >> 2, wi = warp & 3;
float d[TN / 2];""")
rep_k("""wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));
wg_commit();
wg_wait<1>();
if (ii > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));
}
};""", """wg_fence();
#pragma unroll
for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));
wg_commit();
if (er_) {
wg_wait<0>();
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[slot]));
} else {
wg_wait<1>();
if (ii > i0 && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(ii - 1) % S]));
}
}
};""")
rep_k("""if constexpr (!MS) {
wg_wait<0>();
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
} else {""", """if constexpr (!MS) {
wg_wait<0>();
if (!er_ && (tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
} else {""")
rep("""| ((_WCMS if T > 8 else 0) << 20) | (_XFIRST_C << 22)""", """| ((_WCMS if T > 8 else 0) << 20) | (_XFIRST_C << 22) | (_PER << 21)""")
i_ = s.index('_PSS = int(os.environ.get("MUSE_PSS", "1"))')
j_ = s.index("\n", i_)
s = s[:j_ + 1] + '_PER = int(os.environ.get("MUSE_PER", "0"))   # v464: pooler (wgemmc) early ring-slot release\n' + s[j_ + 1:]
open(out_f, "w").write(s)
print("wrote", out_f, len(s.encode()))
