"""v120 = v117 + warm W-unit code: the consumer's W dispatch (switch on the token variant -> run_w<NV>, the whole W
pipeline and its epilogue inlined inside) is one __noinline__ function, run_w_any; consumer warp 0 calls it once per
token variant and kind (W13, W2) on a dry descriptor (stage -1: no stages, epilogue on zeros into scratch rows) while
the other consumer warps wait for their first data. H100 trace (d32, cold L2): every W13 unit's epilogue ended at the
same instant, 6-9 us after its compute (its code first ran there, fetched from a DRAM saturated by the weight streams)."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v117.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v120.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v120"
src = open(SRC).read()


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:120])
    return s.replace(old, new)


src = rep(src, """  uint8_t* ip;               // packed inter tiles of the W passes (W2 B operand), written by W13 epilogues""",
          """  uint8_t* ip;               // packed inter tiles of the W passes (W2 B operand), written by W13 epilogues
  int ipscr;                 // byte offset in ip of a scratch area (the dry W epilogue runs write there)""")
src = rep(src, """  p.ip = ip.data_ptr<uint8_t>();""", """  p.ip = ip.data_ptr<uint8_t>();
  p.ipscr = (int)(ip.numel() - 262144);""")
# run_w: a dry descriptor (stage -1) runs no stages, only the epilogue (on zeros, into scratch rows)
src = rep(src, """#else
#pragma unroll 1
  for (int st = 0; st < NST; st++) {
    const int n = n0 + st, slot = n % NSLOT;""", """#else
  const int nst = d.stage < 0 ? 0 : NST;   // dry run (code warm-up): no stages
#pragma unroll 1
  for (int st = 0; st < nst; st++) {
    const int n = n0 + st, slot = n % NSLOT;""")
# one out-of-line W dispatch (same code for the dry warm-up and the real units)
src = rep(src, """// post an item to the reducer: partial sums (A unit) or a W completion marker""",
          """// The W dispatch, out of line: the dry warm-up at kernel start runs exactly the code (and epilogues) of the real units
__device__ __noinline__ void run_w_any(const Params& p, const Sched& S, const Desc& d, const unsigned char* ring,
                                       uint32_t ring_s, uint32_t bars_s, int n0, int warp, int lane) {
  switch (d.nv) {
    case 16: run_w<16>(p, S, d, ring, ring_s, bars_s, n0, warp, lane); break;
    case 32: run_w<32>(p, S, d, ring, ring_s, bars_s, n0, warp, lane); break;
    case 48: run_w<48>(p, S, d, ring, ring_s, bars_s, n0, warp, lane); break;
    default: run_w<64>(p, S, d, ring, ring_s, bars_s, n0, warp, lane); break;
  }
}

// post an item to the reducer: partial sums (A unit) or a W completion marker""")
src = rep(src, """#ifndef DBG_NOW
    switch (d.nv) {
      case 16: run_w<16>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
      case 32: run_w<32>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
      case 48: run_w<48>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
      default: run_w<64>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
    }
#endif""", """#ifndef DBG_NOW
    run_w_any(p, S, d, ring, ring_s, bars_s, n, warp, lane);
#endif""")
# consumer warp 0: dry runs of this call's W variants, while the first weights are in flight
src = rep(src, """    // epilogue constants: copied since kernel start (every thread's cp.async group, then the barrier)
    asm volatile("cp.async.wait_all;" ::: "memory");
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    consumer(p, S, descs, ring, ring_s, part, bars_s, warp, lane);""",
          """    if (S.nwe > 0 && warp == 0 && !p.nowarm) {
      // warm the W unit code of this call's token variants (its epilogues first run at the end of a W unit, fetched
      // from a DRAM saturated by the weight streams): dry descriptors, no stages, epilogues into scratch rows
      unsigned seen = 0;
      for (int o = 0; o < S.nwe; o++) seen |= 1u << (S.wnv[o] / 16);
      Desc dd;
      dd.e = 0; dd.mt = 0; dd.col0 = 0; dd.ncols = 0; dd.stage = -1; dd.boff = p.ipscr;
      for (int v = 1; v <= 4; v++) {
        if (!(seen & (1u << v))) continue;
        dd.nv = 16 * v;
        for (int k = 3; k <= 4; k++) {
          dd.kind = k;
          run_w_any(p, S, dd, ring, ring_s, bars_s, 0, warp, lane);
        }
      }
    }
    // epilogue constants: copied since kernel start (every thread's cp.async group, then the barrier)
    asm volatile("cp.async.wait_all;" ::: "memory");
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    consumer(p, S, descs, ring, ring_s, part, bars_s, warp, lane);""")
src = rep(src, """  int ipscr;                 // byte offset in ip of a scratch area (the dry W epilogue runs write there)""",
          """  int ipscr;                 // byte offset in ip of a scratch area (the dry W epilogue runs write there)
  int nowarm;                // no W code warm-up (A/B switch)""")
src = rep(src, """  p.ipscr = (int)(ip.numel() - 262144);""", """  p.ipscr = (int)(ip.numel() - 262144);
  static int nowarm = -1;
  if (nowarm < 0) { const char* v = getenv("MUSE_NOWARM"); nowarm = (v && v[0] == '1') ? 1 : 0; }
  p.nowarm = nowarm;""")
src = re.sub(r'"muse_layer_v117(_attn|_moe|_pj)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
