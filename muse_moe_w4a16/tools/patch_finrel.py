"""FINREL: phase A's last whole-unit doneAs release is issued by the weight producer, not by the consumers.

At the A->B transition every consumer warpgroup ran its last phase-A unit's deferred flush in place (kind 1: warpgroup
bar.sync + red.release.gpu on doneAs) before its first phase-B stage: a GPU-scope fence on the critical path of a
synchronized event (the H200 timeline shows a deep DRAM dip at the transition; H100 useg: gap to the first phase-B
segment 2.1 us median). With FINREL the consumers end phase A with the bar.sync only, publish the doneAs index in
shared memory and arrive on a CTA mbarrier (count 4, one per warpgroup), then start phase B at once. The weight producer
(lane 0), which at that moment waits for a free ring slot (the ring holds the first phase-B stages), polls that barrier
while it waits and issues the release (+4: the four warpgroups' arrivals) as soon as all four arrived; cumulativity
(stores -> bar.sync -> mbarrier arrive/test_wait -> red.release.gpu) orders the epilogue stores before it. Other kinds
(split shares, finisher) flush as before. No deadlock: the producer services the barrier inside its slot wait and at
its end, independently of the x producer.
-DOKC_FINREL=1 (default 0). Hybrid file, _X_CUDA_SRC only.
usage: python tools/patch_finrel.py in.py out.py"""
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
    "#ifndef OKC_XFAST\n#define OKC_XFAST 0\n#endif\n#ifndef OKC_FINREL\n#define OKC_FINREL 0  // tools/patch_finrel.py: phase A's last doneAs release by the weight producer\n#endif\n"
    "#if OKC_FINREL && (OKC_XREL || OKC_EARLYW)\n#error \"FINREL: not with XREL / EARLYW\"\n#endif")
rep("  int fwarm;         // OKC_FWARM: this CTA runs the dry pass",
    "  int fwarm;         // OKC_FWARM: this CTA runs the dry pass\n  int frel_idx;      // FINREL: doneAs index of phase A's last whole unit (-1: none)")
# barrier 20: the consumers' end of phase A (one arrival per warpgroup)
rep("    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? (OKC_MERGEF ? 2 : 1) : k < BX_F ? NW : k < BX_E ? 1 : NW);",
    "    for (int k = 0; k < BX_E + WGS_NX; ++k) mbar_init(S.bars + k, k < BW_E ? (OKC_MERGEF ? 2 : 1) : k < BX_F ? NW : k < BX_E ? 1 : NW);\n"
    "#if OKC_FINREL\n    static_assert(BX_E + WGS_NX <= 20, \"FINREL barrier\");\n    mbar_init(S.bars + 20, 4);\n#endif")
# consumers: phase A's final flush
rep("""  wgs_flush<PB>(p, S, pd);
#if OKC_XREL""", """#if OKC_FINREL
  if constexpr (!PB) {
    // FINREL: a whole unit's release goes to the weight producer; the warpgroup only orders its epilogue stores
    const int wt = threadIdx.x & 127, wg = WARP_IDX(threadIdx.x) >> 2;
    int idx = -1;
    if (pd.kind == 1) {
      asm volatile("bar.sync %0, 128;\\n" ::"r"(3 + wg) : "memory");
      idx = (pd.u >> 5) * 16 + ((pd.u & 31) >> 1);
      pd.kind = 0;
    } else {
      wgs_flush<PB>(p, S, pd);
    }
    if (wt == 0) {
      *reinterpret_cast<volatile int*>(&S.frel_idx) = idx;  // (every warpgroup writes the same value)
      mbar_arrive1(S.bars + 20);
    }
  } else {
    wgs_flush<PB>(p, S, pd);
  }
#else
  wgs_flush<PB>(p, S, pd);
#endif
#if OKC_XREL""")
# weight producer: service the barrier while waiting for a free slot, and at its end
rep("""  int ws = 0, n = 0;
  uint32_t wph = 0;
  int pb = 0, i = 0, gs = -1;""", """  int ws = 0, n = 0;
  uint32_t wph = 0;
  int pb = 0, i = 0, gs = -1;
#if OKC_FINREL
  bool frel = true;  // phase A's last release still to issue (once the four warpgroups arrived on barrier 20)
  auto frel_test = [&]() -> bool {
    uint32_t ok;
    asm volatile("{\\n .reg .pred p;\\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], 0;\\n selp.u32 %0, 1, 0, p;\\n}\\n"
                 : "=r"(ok) : "r"(smem_u32(S.bars + 20)) : "memory");
    return ok != 0;
  };
  auto frel_do = [&]() {
    const int idx = *reinterpret_cast<volatile int*>(&S.frel_idx);
    if (idx >= 0) asm volatile("red.release.gpu.global.add.s32 [%0], %1;\\n" ::"l"(p.doneAs + idx), "r"(4) : "memory");
    frel = false;
  };
#endif""")
rep("""        if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
        uint64_t* bar = S.bars + BW_F + ws;""", """#if OKC_FINREL
        if (n >= WGS_NS && frel) {
          uint32_t ok;
          for (;;) {
            asm volatile("{\\n .reg .pred p;\\n mbarrier.test_wait.parity.shared::cta.b64 p, [%1], %2;\\n selp.u32 %0, 1, 0, p;\\n}\\n"
                         : "=r"(ok) : "r"(smem_u32(S.bars + BW_E + ws)), "r"(wph ^ 1) : "memory");
            if (ok) break;
            if (frel_test()) { frel_do(); break; }
            __nanosleep(32);
          }
        }
#endif
        if (n >= WGS_NS) wgs_wait(S.bars + BW_E + ws, wph ^ 1, 1000 + gs);
        uint64_t* bar = S.bars + BW_F + ws;""")
rep("""  run(0x7fffffff);
}
#endif
// x producer: one bulk copy per stage (lane 0)""", """  run(0x7fffffff);
#if OKC_FINREL
  if (frel) {
    while (!frel_test()) __nanosleep(64);
    frel_do();
  }
#endif
}
#endif
// x producer: one bulk copy per stage (lane 0)""")
out = full[:_a] + src + full[_b:]
open(sys.argv[2], "w").write(out)
print("patched ->", sys.argv[2])
