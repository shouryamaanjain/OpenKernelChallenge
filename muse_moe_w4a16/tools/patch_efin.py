"""EFIN: the external WGS kernel finished with a grid barrier and then the final pass (per token: its routes' y rows,
the RMS norms, the weighted sum), so the whole pass sat after the LAST CTA's phase B (grid-80 timing-only probe that
skips it: -2.2..-4.5 us at bs32, -5 us at bs128, -9 us at bs256). With -DOKC_EFIN=1 there is no grid barrier:
  - every phase-B unit end releases a per-expert count (p.doneA[e], unused by the WGS build): a whole unit's four
    warpgroups through the deferred flush (new kind 4, like phase A's doneAs release), a split unit's designated
    finisher after its epilogue; an expert is done at 64 x its job count (16 units x 4 warpgroups per job);
  - a CTA that has finished its phase B claims tokens from a per-launch counter (p.ctr[6 + gen % 2], zeroed one
    launch ahead like the barrier counter), waits (ld.acquire) until every local route's expert is done, then runs the
    same per-token final as before; the late CTAs find the tokens already taken;
  - the last CTA out (atom.acq_rel exit count on the old barrier counter) zeroes the per-launch flags and bumps the
    launch generation (it used to be the barrier's last arrival). FWARM's dry pass is not reached.
Hybrid file, _X_CUDA_SRC only; -DOKC_EFIN=1 (default 0: the code compiles as before).
usage: python tools/patch_efin.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index("\n_X_CUDA_SRC = r'''") + 1
_b = full.index("\n'''", _a) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:160])
    src = src.replace(old, new)


rep("#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif",
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_EFIN\n#define OKC_EFIN 0  // tools/patch_efin.py\n#endif\n"
    "#ifndef OKC_EFINMIN\n#define OKC_EFINMIN 64  // EFIN: batches above this many tokens (the barrier path below)\n#endif")
# (a) a whole phase-B unit: the expert's count, deferred like phase A's doneAs release
rep("""  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred
#endif""", """  if (!PB) pd = WgsPend{1, u, -1, 0};  // the doneA release waits until the stores are done: deferred
#endif
#if OKC_EFIN == 1
  if (PB) pd = WgsPend{4, u, -1, 0};  // EFIN: the expert's phase-B count (release after the warpgroup barrier), deferred
#elif OKC_EFIN == 2
  if (PB && wt == 0) atomicAdd(&S.fcnt[S.jE[j]], 1);  // EFIN 2: counted in shared memory, released at the phase-B end
#endif""")
# (b) the deferred flush of kind 4
rep("""    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }""", """    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
    pd.kind = 0;
    return;
  }
#if OKC_EFIN == 1
  if (pd.kind == 4) {  // EFIN: a whole phase-B unit's warpgroup epilogue is done (stores ordered by the barrier above)
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\\n" ::"l"(p.doneA + S.jE[j]) : "memory");
    pd.kind = 0;
    return;
  }
#endif""")
# (c) a split phase-B unit's finisher
rep("""    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
#endif
  }
}""", """    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + j * 16 + (ub >> 1)), "r"(1) : "memory");
#endif
  }
#if OKC_EFIN == 1
  if (PB) {  // EFIN: the finisher's epilogue of a split phase-B unit is done
    asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
    if (wt == 0) asm volatile("red.release.gpu.global.add.s32 [%0], 1;\\n" ::"l"(p.doneA + S.jE[j]) : "memory");
  }
#elif OKC_EFIN == 2
  if (PB && wt == 0) atomicAdd(&S.fcnt[S.jE[j]], 1);  // EFIN 2: counted in shared memory, released at the phase-B end
#endif
}""")
# (d0) EFIN 2: the shared per-expert phase-B counts start at zero (fcnt belongs to the FAST1 / SPLIT builds only)
rep("""  route(p, S);
#if OKC_WGS && OKC_WGSPR""", """#if OKC_EFIN == 2
  if (tid < 32) S.fcnt[tid] = 0;  // EFIN 2: this CTA's phase-B completions per expert
#endif
  route(p, S);
#if OKC_WGS && OKC_WGSPR""")
# (d) the next launch's claim counter, zeroed one launch ahead like the barrier counter
rep("""    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;""",
    """    if (blockIdx.x == 0 && tid == 0) p.ctr[4 + ((S.gen + 1) & 1)] = 0;
#if OKC_EFIN
    if (blockIdx.x == 0 && tid == 0) p.ctr[6 + ((S.gen + 1) & 1)] = 0;  // EFIN: the next launch's token counter
#endif""")
# (e) the barrier-free end: claimed tokens, each after its experts' phase B
i = src.index("    const int tk_beg = fpass ? (int)blockIdx.x")
k = src.index("#pragma unroll\n      for (int sl = 0; sl < 8; ++sl) qv[sl] = S.pos[tk * 8 + sl];", i)
j = src.index("      CTA_SYNC();  // red is reused by the next token\n    }\n#endif", k)
body = src[k:j + len("      CTA_SYNC();  // red is reused by the next token\n")]
assert body.count("if (fpass) ") == 2
body = body.replace("if (fpass) ", "")
efin = """#if OKC_EFIN
  // EFIN: no grid barrier. Tokens are claimed from a per-launch counter by CTAs whose phase B is over; a token waits
  // until every local route's expert has its 64 x jobs phase-B counts (released after the y stores), then runs the
  // per-token final below. The last CTA out zeroes the per-launch flags and bumps the launch generation.
  if (p.M > OKC_EFINMIN) {  // (at small batches the barrier path's warmed final is as fast: bs <= EFINMIN keeps it)
    static_assert(HD == NT * 8, "8 columns per thread");
    float* red = reinterpret_cast<float*>(xbuf);
    const int lane = tid & 31, warp = WARP_IDX(tid);
    int* claim = p.ctr + 6 + (S.gen & 1);
    CTA_SYNC();  // this CTA's phase B and its last deferred flushes are done: the ring is free for red
#if OKC_EFIN == 2
    // the CTA's phase-B completions per expert, one release each (cumulative over every warpgroup's y stores, which the
    // barrier above ordered first; this CTA's stream is over, so the fences drain fast)
    if (tid < 32 && S.fcnt[tid] > 0)
      asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneA + tid), "r"(S.fcnt[tid]) : "memory");
#endif
    DBG(4);
#pragma unroll 1
    for (;;) {
      if (tid == 0) S.preissued = atomicAdd(claim, 1);  // (preissued is unused by the WGS build after its start)
      CTA_SYNC();
      const int tk = S.preissued;
      if (tk >= p.M) break;
      if (tid < 8) {
        const int e = S.eid[tk * 8 + tid];
        if (e >= 0) {
          const int c = S.cnt[e];
          const int need = 64 * (c > SK_T ? (c + FT_T - 1) / FT_T : 1);
          while (ld_acquire(p.doneA + e) < need) __nanosleep(64);
        }
      }
      CTA_SYNC();  // (the acquiring threads' view of the y rows, for the whole CTA)
      int qv[8];
""" + body + """    }
    if (tid == 0) {
      int old;
      asm volatile("atom.acq_rel.gpu.global.add.s32 %0, [%1], 1;\\n" : "=r"(old) : "l"(p.ctr + 4 + (S.gen & 1)) : "memory");
      S.preissuedB = old == (int)gridDim.x - 1;
    }
    CTA_SYNC();
    if (S.preissuedB) {  // the last CTA out: every other CTA is done with this launch's flags
      for (int i = tid; i < JMAX; i += NT) { p.doneA[i] = 0; p.xready[i] = 0; }
      for (int i = tid; i < JMAX * 16; i += NT) p.doneAs[i] = 0;
      if (tid < 2) p.ctr[tid] = 0;
      CTA_SYNC();
      if (tid == 0) { __threadfence(); atomicAdd(p.ctr + 3, 1); }
    }
    DBG(5);
    return;
  }
#endif
"""
rep("""  asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");
  // grid barrier on this launch's counter""", """  asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");
""" + efin + """  // grid barrier on this launch's counter""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
