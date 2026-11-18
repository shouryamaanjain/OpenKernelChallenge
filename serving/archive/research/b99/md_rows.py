#!/usr/bin/env python3
"""Markdown rows (pos | kernel | stream | grid | mean us | gap to next us) from census.py --json, one part.
   md_rows.py JSON PART [--main STREAM]"""
import json, sys
J = json.load(open(sys.argv[1])); P = J[sys.argv[2]]
main = int(sys.argv[3]) if len(sys.argv) > 3 else None
def nm(r):
    n = r["name"]
    for a, b in (("at::native::", ""), ("anon::", ""), ("nvjet_sm90_", "nvjet "), ("cublasLt::", "")):
        n = n.replace(a, b)
    if "gmemalign" in n:
        n = "CuTe-DSL RMSNorm (" + ("add+norm" if n.startswith("el_object") else "norm") + ")"
    if "HAttentionForwardSm90" in n or "hAttentionForwardSm90" in n:
        n = "FA (CuTe) fwd Sm90"
    if "lashAttentionForwardCombine" in n:
        n = "FA (CuTe) combine"
    if n.startswith("iton_poi_fused_add_arange"):
        n = "triton _grouped_conv (compiled)"
    return n[:70]
print(f"<!-- {sys.argv[1]} {sys.argv[2]}: {P['n']}/{P['of']} instances, wall {P['wall']:.1f} us, sum of means {P['sum_mean']:.1f} us -->")
for r in P["rows"]:
    st = "" if main is None else ("main" if r["stream"] == main else f"s{r['stream']}")
    print(f"| {r['pos']} | `{nm(r)}` | {r['stream']} | {r['grid']} | {r['mean']:.2f} | {r['ngap']:.2f} |")
