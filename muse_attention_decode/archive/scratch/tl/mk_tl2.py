"""Instrument a submission with %globaltimer stamps in several kernels.
usage: mk_tl2.py SRC DST MODNAME [KERNEL_ANCHOR SPEC.json OFFSET]...   (OFFSET is added to every stamp index of that spec)
Optionally append a probe body: --body probe_body.py (its code is appended and run at import)."""
import json, sys, re
args = sys.argv[1:]
body_py = None
if "--body" in args:
    i = args.index("--body"); body_py = args[i + 1]; del args[i:i + 2]
src, dst, mod = args[:3]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s)
s = s.replace(m.group(0), f'load_inline("{mod}"')
s = s.replace("struct Params {", "struct Params {\n  long long* ph;", 1)
s = s.replace("DEVI uint32_t smem_u32(", 'DEVI long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }\n'
              '#define STPT(i, cond) do { if (cond) p.ph[(size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 64 + (i)] = gtime(); } while (0)\n'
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
rest = args[3:]
for j in range(0, len(rest), 3):
    kanchor, spec, off = rest[j], rest[j + 1], int(rest[j + 2])
    k0 = s.index(kanchor)
    for idx, cond, anchor, where in json.load(open(spec)):
        i = s.find(anchor, k0)
        assert i >= 0, anchor
        stamp = f"STPT({off} + ({idx}), {cond});"
        jj = i + len(anchor) if where == "after" else i
        if jj == 0 or s[jj - 1] == "\n":
            stamp += "\n"
        s = s[:jj] + stamp + s[jj:]
if body_py:
    s += "\n\n" + open(body_py).read()
open(dst, "w").write(s)
print("wrote", dst)
