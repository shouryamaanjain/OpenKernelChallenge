"""v121 = v117 + W-unit code warm-up through the item stream: the producer of the last CTA emits dry W items first
(stage -1: one ring slot, no data; the consumers run the normal inlined W path with no stages, the epilogues on zeros
into scratch rows, no reducer marker), one per token variant of this call and kind (W13, W2). Their code then sits in
L2 when the real W units end (H100 trace, d32, cold L2: every W13 unit's epilogue ended at the same instant, 6-9 us
after its compute: code fetched from a DRAM saturated by the weight streams). MUSE_NOWARM=1 disables it."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v117.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v121.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v121"
WCTAS = sys.argv[4] if len(sys.argv) > 4 else "1"   # CTAs (the last ones) that run the dry items
src = open(SRC).read()


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:120])
    return s.replace(old, new)


src = rep(src, """  uint8_t* ip;               // packed inter tiles of the W passes (W2 B operand), written by W13 epilogues""",
          """  uint8_t* ip;               // packed inter tiles of the W passes (W2 B operand), written by W13 epilogues
  int ipscr;                 // byte offset in ip of a scratch area (the dry W items' epilogues write there)
  int warm;                  // CTAs (the last ones) that run dry W items first (code warm-up); 0 = off""")
src = rep(src, """  p.ip = ip.data_ptr<uint8_t>();""", """  p.ip = ip.data_ptr<uint8_t>();
  p.ipscr = (int)(ip.numel() - 262144);
  static int warm = -1;
  if (warm < 0) { const char* v = getenv("MUSE_NOWARM"); warm = (v && v[0] == '1') ? 0 : __WCTAS__; }
  p.warm = warm;""".replace("__WCTAS__", WCTAS))
# run_w: a dry descriptor (stage -1) runs no stages and releases its one slot; the epilogues run on zeros
src = rep(src, """#else
#pragma unroll 1
  for (int st = 0; st < NST; st++) {
    const int n = n0 + st, slot = n % NSLOT;""", """#else
  const int nst = d.stage < 0 ? 0 : NST;   // dry item (code warm-up): no stages
  if (d.stage < 0) mbar_arrive_lane0(bars_s + (NSLOT + n0 % NSLOT) * 8, lane);
#pragma unroll 1
  for (int st = 0; st < nst; st++) {
    const int n = n0 + st, slot = n % NSLOT;""")
# consumer: a dry item used one slot and posts nothing
src = rep(src, """#ifndef DBG_NOW
    switch (d.nv) {
      case 16: run_w<16>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
      case 32: run_w<32>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
      case 48: run_w<48>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
      default: run_w<64>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
    }
#endif
    n += wstages(d.nv);""", """#ifndef DBG_NOW
    switch (d.nv) {
      case 16: run_w<16>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
      case 32: run_w<32>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
      case 48: run_w<48>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
      default: run_w<64>(p, S, d, ring, ring_s, bars_s, n, warp, lane); break;
    }
#endif
    if (d.stage < 0) {   // dry item: one slot, no reducer marker
      n++;
      continue;
    }
    n += wstages(d.nv);""")
# loader: a dry item's slot gets the loader's arrival without bytes
src = rep(src, """    if (d.stage == 0 && lane == 0) {
      // ready: all packing done (W13) or the expert's W13 units complete (W2); acquire, then order for the async proxy""",
          """    if (d.stage < 0) {   // dry item (code warm-up): no token tile
      mbar_arrive_lane0(bars_s + slot * 8, lane);
      continue;
    }
    if (d.stage == 0 && lane == 0) {
      // ready: all packing done (W13) or the expert's W13 units complete (W2); acquire, then order for the async proxy""")
# producer: the last p.warm CTAs emit the dry items first
src = rep(src, """  } else
#endif
  for (int ph = 0; ph < 2; ph++) {
    const int ni = n_items(S, ph);""", """  } else
#endif
  if ((int)blockIdx.x >= (int)gridDim.x - p.warm && S.nwe > 0) {
    // code warm-up: one dry W item per token variant of this call and kind, ahead of this CTA's real items
    unsigned seen = 0;
    for (int o = 0; o < S.nwe; o++) seen |= 1u << (S.wnv[o] / 16);
    for (int v = 1; v <= 4; v++) {
      if (!(seen & (1u << v))) continue;
      for (int k = 3; k <= 4; k++, n++) {
        const int slot = n % NSLOT;
        mbar_wait_s(bars_s + (NSLOT + slot) * 8, ((n / NSLOT) & 1) ^ 1);
        Desc dd;
        dd.kind = k; dd.e = 0; dd.mt = 0; dd.col0 = 0; dd.ncols = 0; dd.stage = -1; dd.nv = 16 * v; dd.boff = p.ipscr;
        descs[slot] = dd;
        mbar_arrive(bars_s + (2 * NSLOT + slot) * 8);
        mbar_arrive(bars_s + slot * 8);   // the producer's arrival (no bytes); the loader adds its own
      }
    }
  }
  for (int ph = 0; ph < 2; ph++) {
    const int ni = n_items(S, ph);""")
src = re.sub(r'"muse_layer_v117(_attn|_moe|_pj)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
