"""v87 = v86 with the co-resident attention only for T <= 8 (at B = 16/32 the early KV gathers slow the qkv GEMV),
and the q_len-8 attention kernels (attn8, attn8w, attn8h) computing their RoPE tables before griddepcontrol.wait."""
import sys
src = open(sys.argv[1]).read()
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (old[:100], src.count(old))
    src = src.replace(old, new)
rep("""10 | ((1 << 24) if (L == 1 and _COR) else 0))""", """10 | ((1 << 24) if (L == 1 and T <= 8 and _COR) else 0))""")
pre = """  if (p.rope) {   // RoPE table before the wait: sincosf of ~1e5-radian angles takes the slow range reduction
    for (int k = tid; k < L * 32; k += blockDim.x) {
      const int j = k >> 5, i = k & 31;
      float sn, cn;
      sincosf((float)(s + j) * __ldg(p.inv_freq + i), &sn, &cn);
      sct[2 * k] = cn;
      sct[2 * k + 1] = sn;
    }
  }
"""
rep("""  cluster_arrive();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel""",
    """  cluster_arrive();
""" + pre + """  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel""", 3)
rep("""  if (p.rope) {
    for (int k = tid - 128; k < L * 32; k += NT8 - 128) {
      const int j = k >> 5, i = k & 31;
      float sn, cn;
      sincosf((float)(s + j) * sinv[i], &sn, &cn);
      sct[2 * k] = cn;
      sct[2 * k + 1] = sn;
    }
    named_bar(2, NT8 - 128);
  }""", """  if (p.rope) named_bar(2, NT8 - 128);""", 2)
rep("""    if (p.rope) {
      for (int k = tid - 128; k < L * 32; k += H_NT - 128) {
        const int j = k >> 5, i = k & 31;
        float sn, cn;
        sincosf((float)(s + j) * sinv[i], &sn, &cn);
        sct[2 * k] = cn;
        sct[2 * k + 1] = sn;
      }
      named_bar(2, H_NT - 128);
    }""", """    if (p.rope) named_bar(2, H_NT - 128);""")
src = src.replace("muse_layer_v86", "muse_layer_v87")
open(sys.argv[2], "w").write(src)
print("ok")
