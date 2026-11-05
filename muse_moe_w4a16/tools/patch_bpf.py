"""Patch an A-path submission (sub_v161i-style source) with BPF: each consumer warp prefetches its own B slice of the
NEXT unit's W2 run (a phase-1 key change with <= BPF_COLS tokens) into a private 3 KB shared-memory slot with cp.async
while it computes the current unit, then reads the slot at the switch (sentinel-checked, global fallback when stale).
Local IT2 traces (Oct 31): the first phase-1 item's B load is 1.0-2.4 us and every later phase-1 switch ~1.0-1.2 us
(an L2 round trip behind ~72 KB of in-flight weights, exposed by the sentinel check), vs ~0.3 us at phase-0 switches.
The copy goes out one unit (~1 us) earlier, overlapping the current unit's MMA work.
usage: python tools/patch_bpf.py in.py out.py"""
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


# shared memory: NCW slots of 4 * BPF_COLS lanes x 256 B (each lane's 16 x 16-B B words)
rep("""constexpr int BAR_OFF = CSC_OFF + CSC_BYTES;
""", """#ifdef BPF
#ifndef BPF_COLS
#define BPF_COLS 3
#endif
#ifndef DBG_NOW
#error "BPF: A-only builds"
#endif
constexpr int BPF_WB = 4 * BPF_COLS * 256;      // per consumer warp: lanes 0 .. 4 * BPF_COLS - 1, 256 B each
constexpr int BPF_OFF = CSC_OFF + CSC_BYTES;
constexpr int BPF_BYTES = NCW * BPF_WB;
#else
constexpr int BPF_OFF = CSC_OFF + CSC_BYTES;
constexpr int BPF_BYTES = 0;
#endif
constexpr int BAR_OFF = BPF_OFF + BPF_BYTES;
""")
# helpers after prefetch_b
anchor = "// Warm L1 with this warp's B rows of an upcoming A unit (W2 rows only once the expert's W13 count is complete).\n"
helpers = r"""#ifdef BPF
// BPF: this warp's B slice of a W2 run's rows (lanes g < ncols: 16 x 16 B each) into its staging slot (cp.async.cg,
// one commit group); the rows are read back at the run's first unit (bpf_use)
__device__ __forceinline__ void bpf_issue(const Params& p, Sched& S, const Desc& d, int warp, int lane, uint32_t stg) {
  const int g = lane >> 2, c = lane & 3;
  if (g < d.ncols) {
    const int pair = (int)S.pairs[S.off[d.e] + d.col0 + g];
    const __nv_bfloat16* srcp = p.inter + S.coff + (size_t)pair * HD + warp * KPW + 16 * c;
    const uint32_t dst = stg + (uint32_t)lane * 256u;
#pragma unroll
    for (int j = 0; j < JPW; j++) {
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst + j * 32), "l"(srcp + j * 64) : "memory");
      asm volatile("cp.async.cg.shared.global [%0], [%1], 16;\n" ::"r"(dst + j * 32 + 16), "l"(srcp + j * 64 + 8) : "memory");
    }
  }
  asm volatile("cp.async.commit_group;\n" ::: "memory");
}
// the staged rows into the B fragments; false if any lane saw a sentinel (rows not complete when copied)
__device__ __forceinline__ bool bpf_use(const Desc& d, int lane, uint32_t stg, uint4 (&bq)[8][2]) {
  asm volatile("cp.async.wait_all;\n" ::: "memory");
  const bool valid = (lane >> 2) < d.ncols;
  const uint32_t src = stg + (uint32_t)lane * 256u;
  bool stale = false;
#pragma unroll
  for (int j = 0; j < JPW; j++) {
    uint4 a = make_uint4(0u, 0u, 0u, 0u), b = a;
    if (valid) {
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(a.x), "=r"(a.y), "=r"(a.z), "=r"(a.w) : "r"(src + j * 32));
      asm volatile("ld.shared.v4.u32 {%0, %1, %2, %3}, [%4];\n" : "=r"(b.x), "=r"(b.y), "=r"(b.z), "=r"(b.w) : "r"(src + j * 32 + 16));
    }
    bq[j][0] = a;
    bq[j][1] = b;
    stale |= has_sent4(a) | has_sent4(b);
  }
  return !__any_sync(FULL, stale);
}
#endif
"""
assert src.count(anchor) == 1
src = src.replace(anchor, helpers + anchor)
# the run's state: the key whose rows are staged (-1: none in flight)
rep("""#else
      int key_prev = -1, tok_prev = -2;
#endif
      for (;;) {
""", """#else
      int key_prev = -1, tok_prev = -2;
#endif
#ifdef BPF
      int bpf_key = -1;
      const uint32_t bpf_s = smem_u32(smem_dyn() + BPF_OFF + warp * BPF_WB);
#endif
      for (;;) {
""")
# at a key change: the staged rows when they are this run's
rep("""          if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
#endif
#ifdef A16S
#ifndef DBG_NOFILL""", """#ifdef BPF
          if (d.kind == 2 && bpf_key == key) {
            bpf_key = -1;
            if (!bpf_use(d, lane, bpf_s, bq)) load_b(p, S, d, warp, lane, bq);
          } else
#endif
          if (!(d.kind == 1 && key_prev >> 24 == 1 && __all_sync(FULL, tok == tok_prev))) load_b(p, S, d, warp, lane, bq);
#endif
#ifdef A16S
#ifndef DBG_NOFILL""")
# before this unit's MMA work: if the next unit starts a new W2 run of <= BPF_COLS tokens, stage its rows now
rep("""        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef MOE_WS
        const unsigned long long ws0 = gtime();
#endif
#ifdef A16S
        if (d.ncols > 8) {  // an A16 unit""", """#ifdef BPF
        if (bpf_key == -1) {
          const int n1 = n + 1, s1 = n1 % NSLOT;
          // every lane's own acquire of the producer's descriptor release (warp-uniform decision)
          if (__all_sync(FULL, mbar_try(bars_s + (2 * NSLOT + s1) * 8, (n1 / NSLOT) & 1))) {
            const Desc d1 = descs[s1];
            const int key1 = (d1.kind << 24) | (d1.e << 16) | d1.col0;
            // only rows already complete (the helper's W13-count flag): a stale copy costs its wait plus the fallback
            if (d1.kind == 2 && key1 != key && d1.ncols >= 1 && d1.ncols <= BPF_COLS &&
                *reinterpret_cast<volatile int*>(&S.ready1[d1.e])) {
              bpf_issue(p, S, d1, warp, lane, bpf_s);
              bpf_key = key1;
            }
          }
        }
#endif
        float acc[4] = {0.f, 0.f, 0.f, 0.f};
#ifdef MOE_WS
        const unsigned long long ws0 = gtime();
#endif
#ifdef A16S
        if (d.ncols > 8) {  // an A16 unit""")
open(sys.argv[2], "w").write(full[:_a] + src + full[_b:])
print("patched ->", sys.argv[2])
