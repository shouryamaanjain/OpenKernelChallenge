"""v86 = v85 + the q_len-1 attention computes its RoPE table (sincosf of ~80K-radian angles: slow-path range
reduction) BEFORE griddepcontrol.wait (it depends only on the sequence length and inv_freq)."""
import sys
src = open(sys.argv[1]).read()
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (old[:100], src.count(old))
    src = src.replace(old, new)
rope = """  if (p.rope) {
    for (int k = tid; k < L * 32; k += NTHR) {
      const int j = k >> 5, i = k & 31;
      float sn, cn;
      sincosf((float)(s + j) * sinv[i], &sn, &cn);
      sct[2 * k] = cn;
      sct[2 * k + 1] = sn;
    }
  }
"""
rep("""  cp_commit();
""" + rope + """  cp_wait<0>();
  __syncthreads();
""", """  cp_commit();
  cp_wait<0>();
  __syncthreads();
""")
rep("""  // the first tiles' gathers (cached keys only) fly while the qkv GEMV finishes
  for (int tl = 0; tl < STAGES - 1; tl++) { issue_gather(tl, false); cp_commit(); }
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel""",
"""  // the first tiles' gathers (cached keys only) fly while the qkv GEMV finishes
  for (int tl = 0; tl < STAGES - 1; tl++) { issue_gather(tl, false); cp_commit(); }
""" + rope + """  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel""")
src = src.replace("muse_layer_v85", "muse_layer_v86")
open(sys.argv[2], "w").write(src)
print("ok")
