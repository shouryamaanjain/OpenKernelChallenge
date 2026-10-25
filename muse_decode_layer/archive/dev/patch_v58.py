"""sub_v58 = sub_v56 with W-first item order in the moe kernel for M <= 32 (MUSE_WF): a CTA's W units come before
its A units in each phase. Trace (H100, d32 judge routing): with A-first order the single W expert's W13 units ran
at the end of phase 0 (~100 us), its W2 units could only start then, and those CTAs finished ~27 us after the median."""
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v56.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v58.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:80])
    s = s.replace(old, new)


rep("""  int early;                 // stages already issued by warp 0 before the role split (0 or 1)""",
    """  int early;                 // stages already issued by warp 0 before the role split (0 or 1)
  int wf;                    // W-first item order (Params::wf)""")
rep("""  int rr;                    // round-robin A units when a phase has no W units""",
    """  int rr;                    // round-robin A units when a phase has no W units
  int wf;                    // W units before A units in each phase (small M: the W experts' W13 -> W2 path is critical)""")
rep("""  const int n1 = S.a1[ph] - S.a0[ph], na = n1 + S.a3[ph] - S.a2[ph];  // callers went through n_items (range ready)
  if (k >= na) {
    const int kw = k - na;""", """  const int n1 = S.a1[ph] - S.a0[ph], na = n1 + S.a3[ph] - S.a2[ph];  // callers went through n_items (range ready)
  const int nwb = S.nwb[ph];
  const bool isw = S.wf ? k < nwb : k >= na;
  if (!isw) k = S.wf ? k - nwb : k;
  if (isw) {
    const int kw = S.wf ? k : k - na;""")
rep("""  if (tid == 0) { S.rr = p.rr; S.wtr = 0; }""", """  if (tid == 0) { S.rr = p.rr; S.wf = p.wf; S.wtr = 0; }""")
rep("""      if (ld_acquire_cta_c(&S.rready[0]) && S.a1[0] > S.a0[0]) {""",
    """      if (ld_acquire_cta_c(&S.rready[0]) && S.a1[0] > S.a0[0] && (!S.wf || S.nwb[0] == 0)) {""")
rep("""  p.rr = (int)rr;""", """  p.rr = (int)rr;
  static int wf_max = -1;
  if (wf_max < 0) { const char* v = getenv("MUSE_WF"); wf_max = v ? atoi(v) : 32; }
  p.wf = x.size(0) <= wf_max ? 1 : 0;""")
for a, b in (('"muse_layer_v56"', '"muse_layer_v58"'), ('"muse_layer_v56_attn"', '"muse_layer_v58_attn"'),
             ('"muse_layer_v56_moe"', '"muse_layer_v58_moe"')):
    rep(a, b)
open(OUT, "w").write(s)
print("wrote", OUT)
