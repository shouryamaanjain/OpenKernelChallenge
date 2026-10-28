# attn8g3 epilogue ablations (TIMING ONLY, wrong outputs): A1 = no 3-way consumer merge (consumer 0 pushes its own
# partial), A3 = no final cluster merge (return after the partials landed).
import sys, re
src, dst, mode = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(src).read()
a = s.index("__global__ void __launch_bounds__(512, 1) attn8g3_kernel"); z = s.index("def _module():")
k = s[a:z]
def krep(old, new):
    global k
    assert k.count(old) == 1, old[:80]
    k = k.replace(old, new)
if mode == "A1":
    krep("""    if (w > 0) {
      float* my = stg + (w - 1) * 38 * 128;""", """    if (false) {
      float* my = stg + (w - 1) * 38 * 128;""")
    krep("""        for (int k = 1; k < 3; k++) mk[k] = stg[((k - 1) * 38 + 36 + hf) * 128 + wtid];""",
         """        for (int k = 1; k < 3; k++) mk[k] = -INFINITY;""")
    krep("""            for (int k = 1; k < 3; k++) v = fmaf(stg[((k - 1) * 38 + c) * 128 + wtid], wk[k], v);""",
         """            for (int k = 1; k < 3; k++) v = fmaf(0.f, wk[k], v);""")
elif mode == "A3":
    krep("""  mbar_wait(rxbar, 0);
  if (C > 4) {""", """  mbar_wait(rxbar, 0);
  if (p.K == 1) return;
  if (C > 4) {""")
s = s[:a] + k + s[z:]
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok", mode)
