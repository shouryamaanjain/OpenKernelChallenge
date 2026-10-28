# v283 = v276 + attn8g3: the idle gatherer warps run the cluster-merge code once without side effects ("dry") before
# the real pass, so its instructions are in the SM's caches when the partials land (cold after the L2 flush: ~0.9 us).
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:90])
    s = s.replace(old, new)
a = s.index("__global__ void __launch_bounds__(512, 1) attn8g3_kernel")
z = s.index("def _module():")
k = s[a:z]
def krep(old, new, cnt=1):
    global k
    n = k.count(old)
    assert n == cnt, (n, old[:90])
    k = k.replace(old, new)
krep("""  if (!(tid < 128)) cluster_wait();   // consumer 0 waited before its push

  mbar_wait(rxbar, 0);
  if (C > 4) {""", """  if (!(tid < 128)) cluster_wait();   // consumer 0 waited before its push

  // The merge runs once per launch, so its instructions are cold (they miss to DRAM after the L2 flush: ~0.9 us on
  // verify1 sliding). The gatherer warps, idle by now, first run it without side effects (dry: no barrier wait, no
  // stores, one row of whatever the receive buffer holds) so the real pass finds it in the SM's instruction caches.
  #pragma unroll 1
  for (int pass = is_gather ? 0 : 1; pass < 2; pass++) {
  const bool dry = pass == 0;
  if (!dry) mbar_wait(rxbar, 0);
  if (C > 4) {""")
krep("""  const int d8 = lane & 7, gsub = lane >> 3;
  #pragma unroll 1
  for (int ri = tid >> 5; ri < nmine; ri += 512 / 32) {""", """  const int d8 = lane & 7, gsub = lane >> 3;
  #pragma unroll 1
  for (int ri = dry ? 0 : tid >> 5; ri < (dry ? 1 : nmine); ri += 512 / 32) {""")
krep("""      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      if (gsub == 0) {
        const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);""", """      ss += __shfl_xor_sync(0xffffffffu, ss, 4);
      if (gsub == 0 && !dry) {
        const float rr = rsqrtf(ss * (1.f / 64.f) + 1e-5f);""")
krep("""    } else if (gsub == 0) {
      float* ga = p.gpart + ((size_t)(b * p.Hkv + hkv) * ROWS + row) * PSTR;""", """    } else if (gsub == 0 && !dry) {
      float* ga = p.gpart + ((size_t)(b * p.Hkv + hkv) * ROWS + row) * PSTR;""")
krep("""      const int ri = ri0 + (tid >> 3);
      const bool act = ri < nmine;
      const int row = rank + C * (act ? ri : 0);
      const float* rows = RX + (act ? ri : 0) * PSTR_H1;""", """      const int ri = ri0 + (tid >> 3);
      const bool act = ri < nmine && !dry;
      const int row = rank + C * (act ? ri : 0);
      const float* rows = RX + (act ? ri : 0) * PSTR_H1;""")
krep("""        red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
        if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
      }
    }
  }
  }
  if (p.K == 1) return;""", """        red_add_v4(ga + 8 * d8 + 4, acc[4] * sc, acc[5] * sc, acc[6] * sc, acc[7] * sc);
        if (d8 == 0) red_add_f32(ga + 64, lsum * sc);
      }
    }
  }
  }
  }
  if (p.K == 1) return;""")
s = s[:a] + k + s[z:]
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
