"""v138 = v137 with the gate applied inside the attention again (no gate_apply kernel): nogate mode 2 = late gate:
the attention stages nothing at the start (as nogate), and right before its merge/finalize (section 5) it waits for
the gate GEMV (griddepcontrol.wait: the previous kernel) and fills its sigmoid table from the fp32 gate accumulator
(new attn_run argument `gate`, [T, 1024])."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v137.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v138.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v138"
src = open(SRC).read()
OLDTAG = re.search(r'"muse_layer_(v\d+)_moe"', src).group(1)


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:140])
    return s.replace(old, new)


src = rep(src, "  int nogate;   // layer: the gate is applied later (wgemmg): write the normalized rows, no gate staging",
          "  int nogate;   // layer: 1 = no gate (applied later); 2 = late gate: from `gate` (fp32 [T, 1024]) before the merge\n  const float* gate;")
LATE1 = """  if (p.nogate == 2) {   // late gate: the gate GEMV (previous kernel) is complete after this wait
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int k = tid; k < nmine * 32; k += NTHR) {
      const int ri = k >> 5, dp = k & 31, row = rank + C * ri;
      const int j = row >> 4, qh = grp * 16 + (row & 15);
      const float2 gv = __ldcg(reinterpret_cast<const float2*>(p.gate + (size_t)(tok0 + j) * (p.Hq * 64) + qh * 64 + 2 * dp));
      reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gv.x)),
                                                            rcp_approx(1.f + ex2(-1.4426950408889634f * gv.y)));
    }
    __syncthreads();
  }
"""
k0 = src.index("__global__ void __launch_bounds__(NTHR, 2) attn_kernel(")
k1 = src.index("\n}\n", src.index("  if (s_flag[0] == 0) return;", k0))
kern = src[k0:k1]
kern = rep(kern, """  if (TCM) {   // tensor-core merge (host: only where padding the contributions to 16 rows costs <= 2 rows)""",
           LATE1 + """  if (TCM) {   // tensor-core merge (host: only where padding the contributions to 16 rows costs <= 2 rows)""")
src = src[:k0] + kern + src[k1:]
LATE8 = """  if (p.nogate == 2) {   // late gate: the gate GEMV (previous kernel) is complete after this wait
    asm volatile("griddepcontrol.wait;" ::: "memory");
    for (int k = tid; k < nmine * 32; k += NTG) {
      const int ri = k >> 5, dp = k & 31, row = rank + C * ri;
      const int j = row >> 3, qh = hkv * 8 + (row & 7);
      const float2 gv = __ldcg(reinterpret_cast<const float2*>(p.gate + (size_t)(tok0 + j) * (p.Hq * 64) + qh * 64 + 2 * dp));
      reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gv.x)),
                                                            rcp_approx(1.f + ex2(-1.4426950408889634f * gv.y)));
    }
    __syncthreads();
  }
"""
k0 = src.index("__global__ void __launch_bounds__(NTG, 1) attn8g_kernel(")
k1 = src.index("\n}\n", src.index("  if (s_flag[0] == 0) return;", k0))
kern = src[k0:k1]
kern = rep(kern, """  if (wg == 0 || wg == 1 || wg == 3) cluster_wait();

  mbar_wait(rxbar, 0);
""", """  if (wg == 0 || wg == 1 || wg == 3) cluster_wait();

  mbar_wait(rxbar, 0);
""" + LATE8)
src = src[:k0] + kern + src[k1:]
# attn_run: new trailing argument
for sig_end in ("         int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale) {",
                "         int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale);"):
    src = rep(src, sig_end, sig_end.replace("double qk_scale)", "double qk_scale, torch::Tensor gate)"), 1)
src = rep(src, "  p.nogate = (pt_prefetch >> 20) & 1;\n",
          "  p.nogate = (pt_prefetch >> 20) & 3;\n  p.gate = gate.numel() ? gate.data_ptr<float>() : nullptr;\n")
# kernel_fn: late gate, no gate_apply
src = rep(src, """                         | ((1 << 20) if (T <= GEMV_MAX_T and qsplit) else 0), cfg["sm_scale"] * cfg["qk_scale_factor"])""",
          """                         | ((2 << 20) if (T <= GEMV_MAX_T and qsplit) else 0), cfg["sm_scale"] * cfg["qk_scale_factor"],
                         gacc if (T <= GEMV_MAX_T and qsplit) else _NOZERO[0])""")
src = rep(src, """                         data["k_scale"], data["v_scale"], st["inv_freq"], gpart, counter,
                         attn_pre if (T <= GEMV_MAX_T and qsplit) else og, B, L, 16, 2,""",
          """                         data["k_scale"], data["v_scale"], st["inv_freq"], gpart, counter, og, B, L, 16, 2,""")
src = rep(src, """    if T <= GEMV_MAX_T and qsplit:
        ext.gate_apply(attn_pre, gacc, og)
""", "")
src = re.sub(r'"muse_layer_%s(_attn|_moe|_pj)?"' % OLDTAG, lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
