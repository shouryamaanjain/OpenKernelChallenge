"""BSHAPE: in-flight shaping at the external WGS kernel's segment boundaries. A segment's first stage runs the previous
segment's deferred flush (release fence / split-count atomic / finisher read-back): round trips whose responses queue
behind every byte the SM has in flight (~29 ns per KB). The weight producer used to issue the new segment's third stage
as soon as the old segment's last stage freed its slot, so ~3 stages sat in flight during the flush. Now warpgroup 0
bumps a shared segment counter just before that flush, and the producer holds the third stage of each segment (from the
second segment on) until the counter shows it: the flush's requests go out ahead of it, so its responses queue behind
~1 stage instead of ~2. Stages 0 and 1 of the segment are issued as before (no circular wait: stage 0's data is already
there when the counter moves). The producer reproduces the consumers' segmentation (part starts, the [g0, sp) wrap,
unit boundaries), both counting across the two phases. Hybrid file, _X_CUDA_SRC only; -DOKC_BSHAPE=1 (default 0).
usage: python tools/patch_bshape.py in.py out.py"""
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


rep("#ifndef OKC_FIN2\n#define OKC_FIN2 0", "#ifndef OKC_BSHAPE\n#define OKC_BSHAPE 0  // tools/patch_bshape.py\n#endif\n#ifndef OKC_FIN2\n#define OKC_FIN2 0")
# shared counter (WGS builds)
rep("""  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges""",
    """  int wgr[4];         // WGS: this CTA's phase A and phase B unit ranges
  int bsh;            // BSHAPE: segments whose first stage reached the deferred flush (warpgroup 0)""")
# consumer: signal at the deferred-flush point of every segment's first stage
rep("""        if (FIRST && ci == OKC_WGSFCI && pd.kind) {
          if (OKC_USEG && wt == 0) { USEG(segi, 5, gtimer()); USEG(segi, 6, (unsigned long long)u | ((unsigned long long)pd.kind << 20)); }""",
    """        if (OKC_BSHAPE && FIRST && ci == OKC_WGSFCI && wg == 0 && wt == 0) {
          // BSHAPE: this segment's boundary round trips go out now: the producer may issue its third stage
          const int nb = *reinterpret_cast<volatile int*>(&S.bsh) + 1;
          asm volatile("st.release.cta.shared::cta.s32 [%0], %1;\\n" ::"r"(smem_u32(&S.bsh)), "r"(nb) : "memory");
        }
        if (FIRST && ci == OKC_WGSFCI && pd.kind) {
          if (OKC_USEG && wt == 0) { USEG(segi, 5, gtimer()); USEG(segi, 6, (unsigned long long)u | ((unsigned long long)pd.kind << 20)); }""")
# producer (the non-XFAST weight producer): reproduce the segmentation, hold stage 2 of segments >= 1
rep("""  int ws = 0, n = 0;
  uint32_t wph = 0;
  int pb = 0, i = 0, gs = -1;
  // issue stages until n == limit (resumable: pb / i / gs persist)
  auto run = [&](int limit) {
#pragma unroll 1
    for (; pb < 2; ++pb, i = 0, gs = -1) {
      const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
      if (gs < 0) gs = wgs_split(pb, g0, g1);
      const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
      const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
      for (; i < g1 - g0; ++i, ++gs, ++n) {
        if (n >= limit) return;
        if (gs == g1) gs = g0;  // [sp, g1) done: then [g0, sp)
        const int u = gs >> 4, st = gs & 15;
        const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
        if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);""",
    """  int ws = 0, n = 0;
  uint32_t wph = 0;
  int pb = 0, i = 0, gs = -1;
  int segc = 0, kseg = 0;  // BSHAPE: segments started so far / this stage's index in its segment
  // issue stages until n == limit (resumable: pb / i / gs persist)
  auto run = [&](int limit) {
#pragma unroll 1
    for (; pb < 2; ++pb, i = 0, gs = -1) {
      const int g0 = S.wgr[2 * pb], g1 = S.wgr[2 * pb + 1];
      if (gs < 0) gs = wgs_split(pb, g0, g1);
      const int ubl = pb ? 4 : 5;  // log2 of 256-row units per job
      const unsigned char* base = pb ? p.wBs : p.wAs;
#pragma unroll 1
      for (; i < g1 - g0; ++i, ++gs, ++n) {
        if (n >= limit) return;
        bool segst = i == 0 || (gs & 15) == 0;
        if (gs == g1) { gs = g0; segst = true; }  // [sp, g1) done: then [g0, sp)
        const int u = gs >> 4, st = gs & 15;
        const int j = u >> ubl, ub = u & ((1 << ubl) - 1);
        if (OKC_BSHAPE) {
          if (segst) { ++segc; kseg = 0; } else ++kseg;
          if (kseg == 2 && segc >= 2) {  // hold the third stage until this segment's flush requests are out
            int v;
            do {
              asm volatile("ld.acquire.cta.shared::cta.s32 %0, [%1];\\n" : "=r"(v) : "r"(smem_u32(&S.bsh)) : "memory");
            } while (v < segc);
          }
        }
        if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);""")
# init (with the other per-launch smem state, before the join): find a place every WGS build runs
rep("""    for (int w = 0; w < 4; ++w) S.useg[w] = 0;
#if OKC_WGS && OKC_XREL""",
    """    for (int w = 0; w < 4; ++w) S.useg[w] = 0;
#if OKC_WGS
    S.bsh = 0;  // (BSHAPE: read by the weight producer after the join)
#endif
#if OKC_WGS && OKC_XREL""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
