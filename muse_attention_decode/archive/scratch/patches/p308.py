# v308 = base + attn_kernel D1S instance: the ONEH (q_len 1 sliding, one request) path with its launch-time facts made
# compile-time (page 1, K = 1, 2 KV heads, RoPE, 2-tile loops, page-table prefetch): no integer divisions before the
# length load, fewer run-once instructions and branches (cold instruction cache after the L2 flush: ncu shows ~25%
# no-instruction + ~14% constant-cache stalls on decode1 sliding).
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)
rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false>",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false>")
a = s.index("__global__ void __launch_bounds__(HS ? 2 * NTHR : NTHR, 2) attn_kernel(Params p, int chunk) {")
z = s.index("// ---------------------------------------------------------------- q_len 8: FP8 wgmma kernel")
k = s[a:z]
def krep(old, new, cnt=1):
    global k
    n = k.count(old)
    assert n == cnt, (n, old[:100])
    k = k.replace(old, new)
krep("""  const int kc = cid % p.K, rest = cid / p.K;
  const int hk1 = ONEH ? rest % p.Hkv : 0;      // ONEH: the CTA's KV head
  const int grp = ONEH ? (hk1 >> 1) : rest % p.ngrp, b = ONEH ? rest / p.Hkv : rest / p.ngrp;
  const int row_bytes = p.Hkv * 64;""", """  // D1S (decode1 sliding, page 1, K = 1, 2 KV heads): the launch-time facts are compile-time (no divisions ahead of the
  // length load)
  const int Kp = D1S ? 1 : p.K;
  const int kc = D1S ? 0 : cid % p.K, rest = D1S ? cid : cid / p.K;
  const int hk1 = ONEH ? (D1S ? (rest & 1) : rest % p.Hkv) : 0;      // ONEH: the CTA's KV head
  const int grp = ONEH ? (hk1 >> 1) : rest % p.ngrp, b = ONEH ? (D1S ? (rest >> 1) : rest / p.Hkv) : rest / p.ngrp;
  const int row_bytes = (D1S ? 2 : p.Hkv) * 64;
  const int psh = D1S ? 0 : p.page_shift;
  const int rope = D1S ? 1 : p.rope;""")
krep("""  const int nparts = p.K * C, q = kc * C + rank;""", """  const int nparts = Kp * C, q = kc * C + rank;""")
# p.K / p.page_shift / p.rope / p.pt_prefetch uses inside the kernel -> the specialized values
k = k.replace("p.K > 1", "Kp > 1").replace("p.K == 1", "Kp == 1").replace("p.page_shift", "psh").replace("p.rope", "rope")
k = k.replace("const int psh = D1S ? 0 : psh;", "const int psh = D1S ? 0 : p.page_shift;").replace("const int rope = D1S ? 1 : rope;", "const int rope = D1S ? 1 : p.rope;")
k = k.replace("if (p.pt_prefetch) {   // page-table row into L2", "if (D1S || p.pt_prefetch) {   // page-table row into L2")
krep("""  } else for (int tl = 0; tl < 2 * STAGES - 1; tl++) issue_idx(tl);""", """  } else for (int tl = 0; tl < (D1S ? 2 : 2 * STAGES - 1); tl++) issue_idx(tl);""")
krep("""  for (int tl = 0; tl < STAGES - 1; tl++) { issue_gather(tl, false); cp_commit(); }""",
     """  for (int tl = 0; tl < (D1S ? 2 : STAGES - 1); tl++) { issue_gather(tl, false); cp_commit(); }""")
# arrive_last uses p.K as a count argument
k = k.replace("arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, p.K)", "arrive_last(p.counter + (b * p.ngrp + grp) * C + rank, Kp)")
s = s[:a] + k + s[z:]
rep("""    kern = l1st == 3 ? (tcm ? attn_kernel<1, 3, true, true> : attn_kernel<1, 3, false, true>) : (tcm ? attn_kernel<1, STAGES, true, true> : attn_kernel<1, STAGES, false, true>);""",
    """    kern = l1st == 3 ? (tcm ? attn_kernel<1, 3, true, true> : attn_kernel<1, 3, false, true>) : (tcm ? attn_kernel<1, STAGES, true, true> : attn_kernel<1, STAGES, false, true>);
    if (l1st != 3 && page_shift == 0 && K == 1 && Hkv == 2 && C == 16 && rope)   // decode1 sliding, specialized
      kern = tcm ? attn_kernel<1, STAGES, true, true, false, true> : attn_kernel<1, STAGES, false, true, false, true>;""")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
