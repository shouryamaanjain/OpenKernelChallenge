# v509 = v499 + attn8ys EP (template flag; host bit 52, Python G3_WS_EP): the gatherer issues ALL of the CTA's cached (fast) tiles
# in its prologue, right after their page-table entries land -- not only the GWPD = 3 prologue tiles, whose followers waited for
# the consumers' query prep (CTA barrier) before the main loop issued them. The skipped iterations' entry look-ahead is issued too.
import sys
src = open(sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/okc-work/muse_attention_decode/sub_v499.py").read()
YS0 = "__global__ void __launch_bounds__(512, 1) attn8ys_kernel(Params p, int chunk) {"
def rep(old, new, cnt=1, region=None):
    global src
    if region:
        i0 = src.index(region); i1 = src.index("\n}\n", i0)
        seg = src[i0:i1]
        n = seg.count(old); assert n == cnt, (n, old[:90])
        src = src[:i0] + seg.replace(old, new) + src[i1:]
    else:
        n = src.count(old); assert n == cnt, (n, old[:90])
        src = src.replace(old, new)
rep("template <int CC>   // cluster size\n__global__ void __launch_bounds__(512, 1) attn8ys_kernel",
    "template <int CC, bool EP = false>   // cluster size; EP: every cached tile's gathers in the gatherer's prologue\n__global__ void __launch_bounds__(512, 1) attn8ys_kernel")
rep("""    cp_wait<GWPD>();
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");
    for (int tl = GWPD; tl < GWIX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GSW)));
  } else {""", """    cp_wait<GWPD>();
    asm volatile("bar.sync 4, 128;\\n" ::: "memory");
    for (int tl = GWPD; tl < GWIX; tl++) mbar_arrive(idxb0 + 8 * (tl % (2 * GSW)));
    if constexpr (EP) {   // the other cached tiles now (their entries landed; the slot / in-flight waits are trivially met)
      for (int tl = GWPD; tl < min(ntiles, min(GWFL, GWIX)) && fast_tile(tl); tl++) {
        issue_gather(tl, false);
        cp_commit();
        cp_async_arrive(full0 + 8 * (tl % GSW));
        ep_n = tl + 1;
      }
      for (int tl = GWPD; tl < ep_n; tl++)   // the skipped main-loop iterations' entry look-ahead
        if (tl + GWIX - GWPD < ntiles) {
          issue_idx(tl + GWIX - GWPD);
          cp_commit();
          cp_async_arrive(idxb0 + 8 * ((tl + GWIX - GWPD) % (2 * GSW)));
        }
    }
  } else {""", region=YS0)
rep("""  float cs = 0.f;
  bool has_new = false;
  auto clip = [&]() { has_new = p1 > s; };""", """  float cs = 0.f;
  bool has_new = false;
  int ep_n = GWPD;   // EP: tiles [GWPD, ep_n) already gathered by the prologue
  auto clip = [&]() { has_new = p1 > s; };""", region=YS0)
rep("""    #pragma unroll 1
    for (int tl = GWPD; tl < ntiles; tl++) {
      if (tl >= GSW) mbar_wait_cta(empty0 + 8 * ((tl - GSW) % GSW), ((tl - GSW) / GSW) & 1);   // its slot is free""",
    """    #pragma unroll 1
    for (int tl = EP ? ep_n : GWPD; tl < ntiles; tl++) {
      if (tl >= GSW) mbar_wait_cta(empty0 + 8 * ((tl - GSW) % GSW), ((tl - GSW) / GSW) & 1);   // its slot is free""", region=YS0)
rep("""    auto ky = C == 3 ? attn8ys_kernel<3> : attn8ys_kernel<2>;""",
    """    const bool ep = (pt_prefetch >> 52) & 1;   // G3_WS_EP
    auto ky = C == 3 ? (ep ? attn8ys_kernel<3, true> : attn8ys_kernel<3>) : (ep ? attn8ys_kernel<2, true> : attn8ys_kernel<2>);""")
rep("""                  | ((1 << 48) if (G3_WS and length == 8 and cfg["window"] and page == 1 and hkv == 2 and cfg["rope_theta"] and K == 1 and C in (2, 3)) else 0)""",
    """                  | ((1 << 48) if (G3_WS and length == 8 and cfg["window"] and page == 1 and hkv == 2 and cfg["rope_theta"] and K == 1 and C in (2, 3)) else 0)
                  | ((1 << 52) if (G3_WS_EP and length == 8 and cfg["window"]) else 0)""")
rep("""G3_WS = True            # verify16/32 sliding on attn8ys (128-key tiles, K = 1, C = 3 / 2; bit 48)""",
    """G3_WS = True            # verify16/32 sliding on attn8ys (128-key tiles, K = 1, C = 3 / 2; bit 48)
G3_WS_EP = False        # ... the gatherer issues every cached tile in its prologue (bit 52)""")
import re as _re
src = _re.sub(r'load_inline\("muse_attn_v5\d\d\w*"', 'load_inline("muse_attn_v510"', src, count=1) if len(sys.argv) > 2 else src.replace('load_inline("muse_attn_v499"', 'load_inline("muse_attn_v509"')
open(sys.argv[2] if len(sys.argv) > 2 else "/home/ubuntu/okc-work/muse_attention_decode/sub_v509.py", "w").write(src)
print("ok", len(src))
