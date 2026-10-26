"""v119 = v117 + warm W-unit epilogue code: epilogue_w<NV> is __noinline__ (one copy per token variant) and consumer
warp 0 runs it once on zeros into scratch rows right after the start-up (before the first weights land), for the
variants of this call's W passes. H100 trace (d32, cold L2): every W13 unit's epilogue ended at the same instant,
6-9 us after its compute (cold instruction fetch from a DRAM saturated by the weight streams)."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v117.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v119.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v119"
src = open(SRC).read()


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:120])
    return s.replace(old, new)


src = rep(src, """template <int NV>
__device__ __forceinline__ void epilogue_w(const Params& p, const Sched& S, const Desc& d, const float* acc, int mt,
                                           int lane) {""", """template <int NV>
__device__ __noinline__ void epilogue_w(const Params& p, const Sched& S, const Desc& d, const float* acc, int mt,
                                        int lane) {""")
src = rep(src, """  uint8_t* ip;               // packed inter tiles of the W passes (W2 B operand), written by W13 epilogues""",
          """  uint8_t* ip;               // packed inter tiles of the W passes (W2 B operand), written by W13 epilogues
  long long ipscr;           // byte offset in ip of a scratch area (warm-up writes of the W epilogue code)""")
src = rep(src, """  p.ip = ip.data_ptr<uint8_t>();""", """  p.ip = ip.data_ptr<uint8_t>();
  p.ipscr = (long long)ip.numel() - 262144;""")
# consumer warp 0: warm the epilogue code of this call's W token variants (W13 and W2 paths) on zeros
src = rep(src, """    if (S.nwe > 0) {
      prepack_x(p, S, warp, lane);""", """    if (S.nwe > 0 && warp == 0) {
      // warm the (out-of-line) W epilogue code of this call's token variants while the first weights are in flight:
      // code first run at the end of a W unit is fetched from a DRAM saturated by the weight streams
      float z[32];
#pragma unroll
      for (int i = 0; i < 32; i++) z[i] = 0.f;
      unsigned seen = 0;
      for (int o = 0; o < S.nwe; o++) seen |= 1u << (S.wnv[o] / 16);
      Desc dd;
      dd.e = 0; dd.mt = 0; dd.col0 = 0; dd.ncols = 0; dd.stage = 0; dd.boff = (int)p.ipscr;
      for (int k = 3; k <= 4; k++) {
        dd.kind = k;
        if (seen & 2) { dd.nv = 16; epilogue_w<16>(p, S, dd, z, 0, lane); }
        if (seen & 4) { dd.nv = 32; epilogue_w<32>(p, S, dd, z, 0, lane); }
        if (seen & 8) { dd.nv = 48; epilogue_w<48>(p, S, dd, z, 0, lane); }
        if (seen & 16) { dd.nv = 64; epilogue_w<64>(p, S, dd, z, 0, lane); }
      }
    }
    if (S.nwe > 0) {
      prepack_x(p, S, warp, lane);""")
src = re.sub(r'"muse_layer_v117(_attn|_moe|_pj)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
