"""sub_v39 = sub_v37 + MoE: during phase 0 (W13) the producer prefetches its phase-1 (W2) weights into L2 at half the
W13 emission rate (W13 streams are evict_first, so the prefetched lines stay); W2 then streams from L2."""
import sys
SRC = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v37.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v39.py"
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


for a in ("", "_attn", "_moe", "_moetr", "_moetr2"):
    s = s.replace(f'"muse_layer_v37{a}"', f'"muse_layer_v39{a}"')
sub1("__device__ __forceinline__ void prefetch_l1(const void* p) {",
     "__device__ __forceinline__ void prefetch_l2_bulk(const void* src, uint32_t bytes) {\n"
     "  asm volatile(\"cp.async.bulk.prefetch.L2.global [%0], %1;\" ::\"l\"(src), \"r\"(bytes) : \"memory\");\n}\n"
     "__device__ __forceinline__ void prefetch_l1(const void* p) {")
sub1("""  for (int ph = 0; ph < 2; ph++) {
    const int ni = n_items(S, ph);
    for (int k = 0; k < ni; k++) {
      Desc d;
      get_item(S, ph, k, d);
      emit(d, ph);
    }""", """  // phase-1 (W2) weights of this CTA's static items, prefetched into L2 while phase 0 streams (W13 loads are
  // evict_first, so these lines survive); budget: half the bytes of each emitted phase-0 item (W2 is half of W13)
  int pf_k = 0, pf_n = -1, pf_sub = 0, pf_budget = 0;
  auto prefetch_w2 = [&](int bytes) {
    if (pf_n < 0) {
      if (!ld_acquire_cta_c(&S.rready[1])) return;
      pf_n = S.nwb[1] + S.a1[1] - S.a0[1];
    }
    pf_budget += bytes;
    while (pf_budget >= STAGE && pf_k < pf_n) {
      Desc d;
      get_item(S, 1, pf_k, d);
      const int nsub = d.kind >= 3 ? WMT : 1;
      prefetch_l2_bulk(p.w2 + ((size_t)d.e * NMT2 + d.mt + pf_sub) * STAGE, STAGE);
      pf_budget -= STAGE;
      if (++pf_sub == nsub) { pf_sub = 0; pf_k++; }
    }
  };
  for (int ph = 0; ph < 2; ph++) {
    const int ni = n_items(S, ph);
    for (int k = 0; k < ni; k++) {
      Desc d;
      get_item(S, ph, k, d);
      emit(d, ph);
      if (ph == 0) prefetch_w2((d.kind >= 3 ? WMT * STAGE : STAGE) / 2);
    }""")
open(OUT, "w").write(s)
print("wrote", OUT)
