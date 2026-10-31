"""Multi-kernel version of mk_tls: clock64 stamps into a per-CTA __shared__ array, flushed (barrier-free, each thread its own
stamps) at every kernel-level return and at the end; stamp 63 = %globaltimer low bits at stamp 0 (for clock calibration).
usage: mk_tlsm.py SRC DST MODNAME [--lean] [--body body.py] (KERNEL_ANCHOR KERNEL_END SPEC.json)..."""
import json, sys, re
args = sys.argv[1:]
LEAN = "--lean" in args
if LEAN: args.remove("--lean")
body_py = None
if "--body" in args:
    i = args.index("--body"); body_py = args[i + 1]; del args[i:i + 2]
src, dst, mod = args[:3]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s)
s = s.replace(m.group(0), f'load_inline("{mod}"')
s = s.replace("struct Params {", "struct Params {\n  long long* ph;", 1)
s = s.replace("DEVI uint32_t smem_u32(",
              '#define STPT(i, cond) do { if (cond) { const int __si = (i); __stp[__si] = clock64(); __stmask |= 1ull << __si; } } while (0)\n'
              '#define STPG(i, cond) do { if (cond) { long long __g; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(__g)); __stp[(i)] = __g; __stmask |= 1ull << (i); } } while (0)\n'
              '#define STPFLUSH() do { for (unsigned long long __m = __stmask; __m; __m &= __m - 1) { const int __si = __ffsll(__m) - 1; p.ph[(size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 64 + __si] = __stp[__si]; } } while (0)\n'
              "DEVI uint32_t smem_u32(", 1)
s = s.replace("int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale) {",
              "int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale, torch::Tensor ph) {", 1)
s = s.replace("  Params p;\n", "  Params p;\n  p.ph = reinterpret_cast<long long*>(ph.data_ptr());\n", 1)
s = s.replace("int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale);",
              "int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale, torch::Tensor ph);", 1)
s = s.replace("\n_mod = None\n", "\n_mod = None\nPH = None\n", 1)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])\n    return out',
              'cfg["sm_scale"] * cfg["qk_scale_factor"], _ph())\n    return out', 1)
s = s.replace("\ndef kernel_fn(", "\ndef _ph():\n    global PH\n    if PH is None:\n        PH = torch.zeros(4096 * 64, dtype=torch.int64, device='cuda')\n    return PH\n\n\ndef kernel_fn(", 1)
if LEAN:
    old = "torch::Tensor inv_freq, torch::Tensor out, int64_t B, int64_t Hq, int64_t Hkv, double qk_scale"
    assert s.count(old) == 2
    s = s.replace(old, old + ", torch::Tensor ph")
    s = s.replace("  p.qk_scale = (float)qk_scale;\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(16, 2 * Hkv * B, 1);",
                  "  p.qk_scale = (float)qk_scale;\n  p.ph = reinterpret_cast<long long*>(ph.data_ptr());\n  cudaLaunchConfig_t cfg = {};\n  cfg.gridDim = dim3(16, 2 * Hkv * B, 1);", 1)
    s = s.replace('''                             cfg["sm_scale"] * cfg["qk_scale_factor"])
        return out''', '''                             cfg["sm_scale"] * cfg["qk_scale_factor"], _ph())
        return out''', 1)
rest = args[3:]
for j in range(0, len(rest), 3):
    kanchor, kend, spec = rest[j], rest[j + 1], rest[j + 2]
    k0 = s.index(kanchor); k1 = s.index(kend, k0)
    body = s[k0:k1]
    i = body.index("{", body.index("(Params p")) + 1
    body = body[:i] + "\n  __shared__ long long __stp[64];\n  unsigned long long __stmask = 0;\n" + body[i:]
    spans = []; pos = 0
    while True:
        jj = body.find("[&](", pos)
        if jj < 0: break
        o = body.index("{", jj); d = 0; e = o
        while True:
            if body[e] == "{": d += 1
            elif body[e] == "}":
                d -= 1
                if d == 0: break
            e += 1
        spans.append((o, e)); pos = e
    out, last, k2 = [], 0, 0
    while True:
        jj = body.find("return;", k2)
        if jj < 0: break
        if not any(a <= jj <= b for a, b in spans):
            out.append(body[last:jj]); out.append("{ STPFLUSH(); return; }"); last = jj + len("return;")
        k2 = jj + 1
    out.append(body[last:]); body = "".join(out)
    jend = body.rstrip().rfind("}")
    body = body[:jend] + "  STPFLUSH();\n" + body[jend:]
    for idx, cond, anchor, where in json.load(open(spec)):
        ii = body.find(anchor)
        assert ii >= 0, (spec, anchor)
        stamp = (f"STPG({idx[1:]}, {cond});" if str(idx).startswith("G") else f"STPT({idx}, {cond});")
        jj = ii + len(anchor) if where == "after" else ii
        if jj == 0 or body[jj - 1] == "\n":
            stamp += "\n"
        body = body[:jj] + stamp + body[jj:]
    s = s[:k0] + body + s[k1:]
if body_py:
    s += "\n\n" + open(body_py).read()
open(dst, "w").write(s)
print("wrote", dst)
