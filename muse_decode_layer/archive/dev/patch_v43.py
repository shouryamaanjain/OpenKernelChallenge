"""sub_v43 = sub_v41 + MoE early first copy: right after build_order, warp 0 (code warm) computes phase 0's A range
with the closed form when W units exist and issues the CTA's first A unit's TMA before the role split; the producer
starts from item 1. Removes the producer's cold start (setmaxnreg + cold producer code) from the critical path."""
import sys
SRC = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v41.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v43.py"
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


for a in ("", "_attn", "_moe", "_moetr", "_moetr2"):
    s = s.replace(f'"muse_layer_v41{a}"', f'"muse_layer_v43{a}"')
sub1("  int rr;                    // Params::rr\n", "  int rr;                    // Params::rr\n  int early;                 // stages already issued by warp 0 before the role split (0 or 1)\n")
sub1("""  if (warp == 0) build_order(S, lane);
  __syncthreads();""", """  if (warp == 0) {
    build_order(S, lane);
    __syncwarp();
    // early first copy (warp 0's code is warm): the CTA's first A unit goes out before the role split
    if (S.nW[0] > 0) cta_range_fast(S, 0, lane);
    if (lane == 0) {
      int early = 0;
      if (ld_acquire_cta_c(&S.rready[0]) && S.a1[0] > S.a0[0]) {
        Desc d;
        get_item(S, 0, 0, d);
        d.stage = 0;
        descs[0] = d;
        mbar_arrive(bars_s + (2 * NSLOT) * 8);
        mbar_expect_tx(bars_s, STAGE);
        tma_load_ef(ring_s, p.w1 + ((size_t)d.e * NMT1 + d.mt) * STAGE, STAGE, bars_s);
        early = 1;
      }
      S.early = early;
    }
  }
  __syncthreads();""")
sub1("""__device__ void producer(const Params& p, Sched& S, Desc* descs, uint32_t ring_s, uint32_t bars_s) {
  int n = 0;""", """__device__ void producer(const Params& p, Sched& S, Desc* descs, uint32_t ring_s, uint32_t bars_s) {
  int n = S.early;""")
sub1("""  for (int ph = 0; ph < 2; ph++) {
    const int ni = n_items(S, ph);
    for (int k = 0; k < ni; k++) {""", """  for (int ph = 0; ph < 2; ph++) {
    const int ni = n_items(S, ph);
    for (int k = ph == 0 ? S.early : 0; k < ni; k++) {""")
sub1("if (S.nW[ph] > 0 && !cta_range_fast(S, ph, lane)) cta_range(S, ph, lane);",
     "if (S.nW[ph] > 0 && !ld_acquire_cta_c(&S.rready[ph]) && !cta_range_fast(S, ph, lane)) cta_range(S, ph, lane);")
open(OUT, "w").write(s)
print("wrote", OUT)
