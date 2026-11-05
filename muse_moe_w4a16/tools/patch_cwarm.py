"""Patch an A-path submission (sub_v178s3-style) with CWARM: the combine (bs <= 32 builds, non-NCW16 copy) runs its
weighted-sum loop twice per token: a dry pass (coefficients 0, nothing stored) while the token's z cp.asyncs are in
flight, then the real pass after the wait, the sums of squares and the barrier. Both passes execute the same
instructions, so the real pass no longer pays the cold instruction fetch of that section (local H100 trace: 0.8-1.4 us
cold vs 0.41-0.45 warm). Without -DCWARM the build is unchanged.
usage: python tools/patch_cwarm.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index('\nCUDA_SRC = r"""') + 1
_b = full.index('\n"""', _a + 20) + 1
src = full[_a:_b]
sig = "__device__ void combine(const Params& p, Sched& S, unsigned char* ring, int warp, int lane) {"
i0 = src.rindex(sig)  # the non-NCW16 copy (the #else branch)
i1 = src.index("#endif  // NCW16", i0)
body = src[i0:i1]


def rep(old, new):
    global body
    assert body.count(old) == 1, (body.count(old), old[:120])
    body = body.replace(old, new)


# 1. the z loads: commit now, wait later (after the dry pass)
rep("""    asm volatile("cp.async.commit_group;\\ncp.async.wait_all;" ::: "memory");
    float* cred = S.cred[it & 1][warp];""", """#ifdef CWARM
    asm volatile("cp.async.commit_group;" ::: "memory");
    float* cred = S.cred[it & 1][warp];
    float coef = 0.f;
#pragma unroll 1
    for (int cpass = 0; cpass < 2; cpass++) {
    if (cpass == 1) {
    asm volatile("cp.async.wait_all;" ::: "memory");
#else
    asm volatile("cp.async.commit_group;\\ncp.async.wait_all;" ::: "memory");
    float* cred = S.cred[it & 1][warp];
#endif""")
# 2. after the barrier: the coefficients (real pass only)
rep("""    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    float coef = 0.f;
    if (okm >> lane & 1) {""", """    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
#ifndef CWARM
    float coef = 0.f;
#endif
    if (okm >> lane & 1) {""")
# find the end of the coef block: the line that declares o[16]
rep("""    float o[16];
#pragma unroll
    for (int q = 0; q < 16; q++) o[q] = 0.f;""", """#ifdef CWARM
    }  // cpass == 1: the real coefficients; the dry pass keeps coef = 0
#endif
    float o[16];
#pragma unroll
    for (int q = 0; q < 16; q++) o[q] = 0.f;""")
# 3. the store: real pass only, then close the pass loop
rep("""    uint4* op = reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f);
    op[0] = ov[0];
    op[1] = ov[1];
  }
}
""", """    uint4* op = reinterpret_cast<uint4*>(p.out + (size_t)t * HD + f);
#ifdef CWARM
    if (cpass == 1) {
      op[0] = ov[0];
      op[1] = ov[1];
    } else if (__float_as_uint(o[0]) == 0x7fc00001u) {
      op[0] = ov[0];  // never true: keeps the dry pass's arithmetic live
    }
    }  // cpass
#else
    op[0] = ov[0];
    op[1] = ov[1];
#endif
  }
}
""")
src = src[:i0] + body + src[i1:]
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
