"""Patch an A-path submission (sub_v180f-style) with PGATE=<k>: when thread 0 requested the CTA's first slots right
after the routing (S.first > 0: FASTD1 / EARLY2), the producer issues no further weights until consumer warp 0 has
reached a point of its first unit -- k = 1: the first descriptor read, 2: the first unit's B issue (data0),
3: the first unit's MMA loop done. Units 0 and 1 are already in shared memory (~2 units of consumer work), so the
gate costs no data; meanwhile the consumers' cold first-unit code is fetched over an empty response queue instead of
behind the producer's next 72 KB (local stamps: ~0.45 us per cold code step behind them). Reuses WGATE's S.gate.
Without -DPGATE the build is unchanged.
usage: python tools/patch_pgate.py in.py out.py"""
import sys

full = open(sys.argv[1]).read()
_a = full.index('\nCUDA_SRC = r"""') + 1
_b = full.index('\n"""', _a + 20) + 1
src = full[_a:_b]


def rep(old, new, cnt=1):
    global src
    n = src.count(old)
    assert n == cnt, (n, old[:200])
    src = src.replace(old, new)


rep("""#ifdef WGATE
  // no weights before the consumers' warm-up (dry A unit + first token rows): fetched behind in-flight weight bytes,
  // their code and rows wait 2-4 us; the last consumer warp to finish requests thread 0's slots, then opens this gate
  if (S.first) while (!*reinterpret_cast<volatile int*>(&S.gate)) __nanosleep(32);
#endif""", """#if defined(WGATE) || defined(PGATE)
  // no weights before the consumers' warm-up (dry A unit + first token rows): fetched behind in-flight weight bytes,
  // their code and rows wait 2-4 us; the last consumer warp to finish requests thread 0's slots, then opens this gate
  // (PGATE: consumer warp 0 opens it at a point of its first unit; thread 0's slots are in flight or landed)
  if (S.first) while (!*reinterpret_cast<volatile int*>(&S.gate)) __nanosleep(32);
#endif""")
# k = 1: right after the first descriptor read
rep("""#ifdef MOE_IT2
    it2_dw = gtime() - it2_w0;
#endif
    d = descs[slot];
    }""", """#ifdef MOE_IT2
    it2_dw = gtime() - it2_w0;
#endif
    d = descs[slot];
#if defined(PGATE) && PGATE == 1
    if (n == 0 && warp == 0 && lane == 0) *reinterpret_cast<volatile int*>(&S.gate) = 1;
#endif
    }""")
# k = 2: after the first unit's B issue (the data0 trace point)
rep("""#ifdef MOE_TRACE
        if (warp == 0 && lane == 0 && n == 0) TRACE(2);
#endif
        float acc[4] = {0.f, 0.f, 0.f, 0.f};""", """#ifdef MOE_TRACE
        if (warp == 0 && lane == 0 && n == 0) TRACE(2);
#endif
#if defined(PGATE) && PGATE == 2
        if (n == 0 && warp == 0 && lane == 0) *reinterpret_cast<volatile int*>(&S.gate) = 1;
#endif
        float acc[4] = {0.f, 0.f, 0.f, 0.f};""")
# k = 3: after the first unit's MMA loop
rep("""#else
        stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#endif
#ifdef EDISP
        if (edry) break;
#endif""", """#else
        stage_mma(ring + slot * STAGE, warp, lane, bq, acc);
#endif
#if defined(PGATE) && PGATE == 3
        if (n == 0 && warp == 0 && lane == 0) *reinterpret_cast<volatile int*>(&S.gate) = 1;
#endif
#ifdef EDISP
        if (edry) break;
#endif""")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
