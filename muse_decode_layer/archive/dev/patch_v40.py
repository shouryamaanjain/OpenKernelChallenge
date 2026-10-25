"""sub_v40 = sub_v37 + MoE: phases with more than one snake row of W units (T >= 128) order each CTA's items W-first
(coarse units first, fine A units + the dynamic pool last: an LPT-style tail); smaller phases stay A-first."""
import sys
SRC = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v37.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v40.py"
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


for a in ("", "_attn", "_moe", "_moetr", "_moetr2"):
    s = s.replace(f'"muse_layer_v37{a}"', f'"muse_layer_v40{a}"')
sub1("  int nwb[2], a0[2], a1[2];  // this CTA: W items per phase, A unit range per phase\n",
     "  int nwb[2], a0[2], a1[2];  // this CTA: W items per phase, A unit range per phase\n"
     "  int wfirst[2];             // per phase: W items before A items (many W units: coarse first for the tail)\n")
sub1("""    const int D = min(nAll / 4, DQ_PER_CTA * G);
    const int nA = nAll - D;  // static A units
    S.dp[ph] = D;""", """    const int D = min(nAll / 4, DQ_PER_CTA * G);
    const int nA = nAll - D;  // static A units
    S.dp[ph] = D;
    S.wfirst[ph] = nW > G;""")
sub1("""  const int na = S.a1[ph] - S.a0[ph];  // callers went through n_items (range ready)
  if (k >= na) {
    const int kw = k - na;""", """  const int na = S.a1[ph] - S.a0[ph];  // callers went through n_items (range ready)
  const bool wf = S.wfirst[ph];
  if (wf ? k < S.nwb[ph] : k >= na) {
    const int kw = wf ? k : k - na;""")
sub1("""  } else {
    const int j = (S.rr && S.nW[ph] == 0) ? b + k * G : S.a0[ph] + k;""", """  } else {
    if (wf) k -= S.nwb[ph];
    const int j = (S.rr && S.nW[ph] == 0) ? b + k * G : S.a0[ph] + k;""")
open(OUT, "w").write(s)
print("wrote", OUT)
