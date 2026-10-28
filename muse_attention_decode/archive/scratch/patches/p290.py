# v290 = v289 + attn8g3 C <= 4 final merge with the fixed reference (weights l 2^(m - OFFSET), m finite): no max pass.
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
a = s.index("__global__ void __launch_bounds__(512, 1) attn8g3_kernel"); z = s.index("def _module():")
k = s[a:z]
i0 = k.index("  } else {\n  // ---- 5. merge this CTA's rows: G groups of 8 lanes per row")
seg = k[i0:]
def srep(old, new):
    global seg
    assert seg.count(old) == 1, old[:90]
    seg = seg.replace(old, new)
srep("""        } else {
          ml[u] = make_float2(-INFINITY, 0.f);
          hv[u] = make_uint4(0, 0, 0, 0);
        }
      }
      float M = fmaxf(fmaxf(ml[0].x, ml[1].x), fmaxf(ml[2].x, ml[3].x));
      float lsum = 0.f, acc[8];
      #pragma unroll
      for (int e = 0; e < 8; e++) acc[e] = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        const float w = (ml[u].x == -INFINITY) ? 0.f : ml[u].y * ex2(ml[u].x - M);""", """        } else {
          ml[u] = make_float2(0.f, 0.f);   // weight 0
          hv[u] = make_uint4(0, 0, 0, 0);
        }
      }
      const float M = OFFSET;   // fixed reference: bounded logits, finite m
      float lsum = 0.f, acc[8];
      #pragma unroll
      for (int e = 0; e < 8; e++) acc[e] = 0.f;
      #pragma unroll
      for (int u = 0; u < 4; u++) {
        const float w = ml[u].y * ex2(ml[u].x - M);""")
k = k[:i0] + seg
s = s[:a] + k + s[z:]
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
