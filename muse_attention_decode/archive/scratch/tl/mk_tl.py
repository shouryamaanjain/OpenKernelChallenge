"""Instrument a submission file with %globaltimer stamps.
usage: mk_tl.py SRC DST MODNAME KERNEL_START_ANCHOR STAMPSPEC.json
STAMPSPEC: list of [index, cond, anchor_text, where] with where in {"after","before"}; anchors are searched
only after KERNEL_START_ANCHOR (first occurrence at or after it)."""
import json, sys
src, dst, mod, kanchor, spec = sys.argv[1:6]
s = open(src).read()
import re
m = re.search(r'load_inline\("([^"]+)"', s)
s = s.replace(m.group(0), f'load_inline("{mod}"')
# plumbing
s = s.replace("struct Params {", "struct Params {\n  long long* ph;", 1)
s = s.replace("DEVI uint32_t smem_u32(", 'DEVI long long gtime() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }\n'
              '#define STPT(i, cond) do { if (cond) p.ph[(size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 64 + (i)] = gtime(); } while (0)\n'
              "DEVI uint32_t smem_u32(", 1)
s = s.replace("int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale) {",
              "int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale, torch::Tensor ph) {\n  Params p0_; (void)p0_;", 1)
s = s.replace("  Params p;\n", "  Params p;\n  p.ph = reinterpret_cast<long long*>(ph.data_ptr());\n", 1)
s = s.replace("int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale);",
              "int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale, torch::Tensor ph);", 1)
s = s.replace("\n_mod = None\n", "\n_mod = None\nPH = torch.zeros(4096 * 64, dtype=torch.int64, device='cuda')\n", 1)
s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])\n    return out', 'cfg["sm_scale"] * cfg["qk_scale_factor"], PH)\n    return out', 1)
k0 = s.index(kanchor)
for idx, cond, anchor, where in json.load(open(spec)):
    i = s.find(anchor, k0)
    assert i >= 0, anchor
    assert s.find(anchor, i + 1) < 0 or True
    stamp = f"STPT({idx}, {cond});"
    j = i + len(anchor) if where == "after" else i
    if j == 0 or s[j - 1] == "\n":
        stamp = stamp + "\n"
    s = s[:j] + stamp + s[j:]
open(dst, "w").write(s)
print("wrote", dst)
