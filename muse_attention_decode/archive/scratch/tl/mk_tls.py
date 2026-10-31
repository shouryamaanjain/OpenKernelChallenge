"""Like mk_tl3g, but clock64 stamps go to a per-CTA __shared__ array (no global stores on the timed path); every
'return' inside the instrumented kernel and its end flush them (after a __syncthreads) to p.ph.
usage: mk_tls.py SRC DST MODNAME KERNEL_ANCHOR KERNEL_END_ANCHOR SPEC.json"""
import json, sys, re
src, dst, mod, kanchor, kend, spec = sys.argv[1:7]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s)
s = s.replace(m.group(0), f'load_inline("{mod}"')
s = s.replace("struct Params {", "struct Params {\n  long long* ph;", 1)
s = s.replace("DEVI uint32_t smem_u32(",
              '#define STPT(i, cond) do { if (cond) { const int __si = (i); __stp[__si] = clock64(); __stmask |= 1ull << __si; } } while (0)\n'
              '#define STPFLUSH() do { for (unsigned long long __m = __stmask; __m; __m &= __m - 1) { const int __si = __ffsll(__m) - 1; p.ph[(size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 64 + __si] = __stp[__si]; } } while (0)\n'
              "DEVI uint32_t smem_u32(", 1)
LEAN = "--lean" in sys.argv
if not LEAN:
    s = s.replace("int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale) {",
                  "int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale, torch::Tensor ph) {", 1)
    s = s.replace("  Params p;\n", "  Params p;\n  p.ph = reinterpret_cast<long long*>(ph.data_ptr());\n", 1)
    s = s.replace("int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale);",
                  "int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale, torch::Tensor ph);", 1)
s = s.replace("\n_mod = None\n", "\n_mod = None\nPH = None\n", 1)
if not LEAN:
    s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])\n    return out',
                  'cfg["sm_scale"] * cfg["qk_scale_factor"], _ph())\n    return out', 1)
s = s.replace("\ndef kernel_fn(", "\ndef _ph():\n    global PH\n    if PH is None:\n        PH = torch.zeros(4096 * 64, dtype=torch.int64, device='cuda')\n    return PH\n\n\ndef kernel_fn(", 1)
k0 = s.index(kanchor); k1 = s.index(kend, k0)
body = s[k0:k1]
# zero the stamp array at entry; flush before every return and at the end
i = body.index("{", body.index("(Params p")) + 1
body = body[:i] + "\n  __shared__ long long __stp[64];\n  unsigned long long __stmask = 0;\n" + body[i:]
# replace kernel-level 'return;' (not those inside lambdas)
spans = []
pos = 0
while True:
    j = body.find("[&](", pos)
    if j < 0: break
    o = body.index("{", j); d = 0; e = o
    while True:
        if body[e] == "{": d += 1
        elif body[e] == "}":
            d -= 1
            if d == 0: break
        e += 1
    spans.append((o, e)); pos = e
out, last = [], 0
k2 = 0
while True:
    j = body.find("return;", k2)
    if j < 0: break
    if not any(a <= j <= b for a, b in spans):
        out.append(body[last:j]); out.append("{ STPFLUSH(); return; }"); last = j + len("return;")
    k2 = j + 1
out.append(body[last:]); body = "".join(out)
j = body.rstrip().rfind("}")
body = body[:j] + "  STPFLUSH();\n" + body[j:]
for idx, cond, anchor, where in json.load(open(spec)):
    ii = body.find(anchor)
    assert ii >= 0, anchor
    stamp = f"STPT({idx}, {cond});"
    jj = ii + len(anchor) if where == "after" else ii
    if jj == 0 or body[jj - 1] == "\n":
        stamp += "\n"
    body = body[:jj] + stamp + body[jj:]
s = s[:k0] + body + s[k1:]
open(dst, "w").write(s)
print("wrote", dst)
