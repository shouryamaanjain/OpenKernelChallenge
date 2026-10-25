"""sub_v60 = sub_v58 with A-path chunking for M <= 32 (MUSE_ACH): experts with 9..16 tokens run as A units in two
8-token chunks (decode twice, but 1-m-tile units spread over all CTAs) instead of 16-m-tile W units, whose W13 -> W2
chain left the CTAs holding them ~15 us behind the others at T=16 (H100 trace)."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v58.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v60.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


rep("""  int wf;                    // W-first item order (Params::wf)""", """  int wf;                    // W-first item order (Params::wf)
  int ach;                   // A-path chunks: experts with 9..16 tokens are A experts with two 8-token chunks
  int acp[NEXP + 1];         // A experts (order index - nwe): prefix of their chunk counts""")
rep("""  int wf;                    // W units before A units in each phase (small M: the W experts' W13 -> W2 path is critical)""",
    """  int wf;                    // W units before A units in each phase (small M: the W experts' W13 -> W2 path is critical)
  int ach;                   // 9..16-token experts on the A path in two chunks""")
rep("""  if (tid == 0) { S.rr = p.rr; S.wf = p.wf; S.wtr = 0; }""", """  if (tid == 0) { S.rr = p.rr; S.wf = p.wf; S.ach = p.ach; S.wtr = 0; }""")
rep("""  const int ne = lane < n_active ? S.cnt[S.order[lane]] : 0;
  const bool isw = ne >= WMIN;
  const int nwe = __popc(__ballot_sync(FULL, isw));  // a prefix of the order""",
    """  const int ne = lane < n_active ? S.cnt[S.order[lane]] : 0;
  const bool isw = ne >= (S.ach ? 2 * 8 + 1 : WMIN);
  const int nwe = __popc(__ballot_sync(FULL, isw));  // a prefix of the order
  {  // A experts: 8-token chunks (one, or two with ach), prefix over the A part of the order
    const int nch = (!isw && ne > 0) ? (ne + 7) / 8 : 0;
    if (nch > 0) S.nche[S.order[lane]] = nch;
    int inc = nch;
#pragma unroll
    for (int d = 1; d < 32; d <<= 1) {
      const int t = __shfl_up_sync(FULL, inc, d);
      if (lane >= d) inc += t;
    }
    if (lane >= nwe && lane < n_active) S.acp[lane - nwe] = inc - nch;
    if (lane == 31) S.acp[n_active - nwe] = inc;
  }""")
rep("""    S.nA[0] = (n_active - nwe) * NMT1;
    S.nA[1] = (n_active - nwe) * NMT2;""", """    S.nA[0] = S.acp[n_active - nwe] * NMT1;
    S.nA[1] = S.acp[n_active - nwe] * NMT2;""")
rep("""      const int P = (n_active - nwe + 1) / 2 * NMT;  // the first half of the A experts (they are A experts here)""",
    """      const int P = S.acp[(n_active - nwe + 1) / 2] * NMT;  // the first half of the A experts (they are A experts here)""")
# A unit j -> (A expert, chunk, m-tile)
rep("""    const int j = (S.rr && S.nW[ph] == 0) ? b + k * G : k < n1 ? S.a0[ph] + k : S.a2[ph] + (k - n1);
    const int NMT = ph == 0 ? NMT1 : NMT2;
    const int oa = j / NMT;
    const int e = S.order[S.nwe + oa];
    d.kind = 1 + ph;
    d.e = e;
    d.mt = j - oa * NMT;
    d.col0 = 0;
    d.ncols = S.cnt[e];
    d.nv = 0;""", """    const int j = (S.rr && S.nW[ph] == 0) ? b + k * G : k < n1 ? S.a0[ph] + k : S.a2[ph] + (k - n1);
    a_unit(S, ph, j, d);""")
rep("""// A unit j of phase ph (unit order: experts heaviest first, m-tiles within)
__device__ __forceinline__ void a_item(const Sched& S, int ph, int j, Desc& d) {
  const int NMT = ph == 0 ? NMT1 : NMT2;
  const int oa = j / NMT;
  const int e = S.order[S.nwe + oa];
  d.kind = 1 + ph;
  d.e = e;
  d.mt = j - oa * NMT;
  d.col0 = 0;
  d.ncols = S.cnt[e];
  d.nv = 0;
  d.stage = 0;
  d.boff = 0;
}""", """// A unit j of phase ph (unit order: experts heaviest first, then 8-token chunks, m-tiles within)
__device__ __forceinline__ void a_item(const Sched& S, int ph, int j, Desc& d) {
  a_unit(S, ph, j, d);
  d.stage = 0;
  d.boff = 0;
}""")
rep("""__device__ __forceinline__ void get_item(const Sched& S, int ph, int k, Desc& d) {""",
    """// A unit j of phase ph -> descriptor (chunk q = j / NMT of the A experts' chunk list, m-tile j % NMT)
__device__ __forceinline__ void a_unit(const Sched& S, int ph, int j, Desc& d) {
  const int NMT = ph == 0 ? NMT1 : NMT2;
  const int q = j / NMT;
  int lo = 0, hi = S.n_active - S.nwe - 1;  // largest oa with acp[oa] <= q
  while (lo < hi) {
    const int mid = (lo + hi + 1) >> 1;
    if (S.acp[mid] <= q) lo = mid; else hi = mid - 1;
  }
  const int e = S.order[S.nwe + lo], c = q - S.acp[lo];
  d.kind = 1 + ph;
  d.e = e;
  d.mt = j - q * NMT;
  d.col0 = 8 * c;
  d.ncols = min(8, S.cnt[e] - 8 * c);
  d.nv = 0;
}

__device__ __forceinline__ void get_item(const Sched& S, int ph, int k, Desc& d) {""")
rep("""  p.wf = x.size(0) <= wf_max ? 1 : 0;""", """  p.wf = x.size(0) <= wf_max ? 1 : 0;
  static int ach_max = -1;
  if (ach_max < 0) { const char* v = getenv("MUSE_ACH"); ach_max = v ? atoi(v) : 32; }
  p.ach = x.size(0) <= ach_max ? 1 : 0;""")
rep("""  int wf;                    // W units before A units in each phase (small M: the W experts' W13 -> W2 path is critical)
  int ach;""", """  int wf;                    // W units before A units in each phase (small M: the W experts' W13 -> W2 path is critical)
  int ach;""")
for a, b in (('"muse_layer_v58"', '"muse_layer_v60"'), ('"muse_layer_v58_attn"', '"muse_layer_v60_attn"'),
             ('"muse_layer_v58_moe"', '"muse_layer_v60_moe"')):
    rep(a, b)
open(OUT, "w").write(s)
print("wrote", OUT)
