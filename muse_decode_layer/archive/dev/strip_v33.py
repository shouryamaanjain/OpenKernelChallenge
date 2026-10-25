"""sub_v33 = sub_v32 with the main CUDA module reduced to the kernels kernel_fn uses (wgemm, wgemmc, boundaries,
moeprep, cvt) and the dead prepare() packs removed: shorter compile (prepare limit 300 s) and less memory."""
import re
SRC, OUT = "/home/ubuntu/okc-work/muse_decode_layer/sub_v32.py", "/home/ubuntu/okc-work/muse_decode_layer/sub_v33.py"
s = open(SRC).read()
m = re.search(r'\nCUDA_SRC = r"""(.*?)"""\n', s, re.S)
cu = m.group(1)
L = cu.split("\n")


def find(pred, start=0):
    for i in range(start, len(L)):
        if pred(L[i]):
            return i
    raise KeyError


def startswith(p):
    return lambda l: l.startswith(p)


def func_block(sig_prefix):
    """lines of a top-level host function starting with sig_prefix, through its closing '}' line."""
    i = find(startswith(sig_prefix))
    j = find(lambda l: l == "}", i)
    return L[i:j + 1]


parts = []
# 1. header: includes, macros, launch_pdl, mbarrier/TMA helpers, red_add, warp_sum (up to the gemv section)
i_gemv = find(startswith("template <int NT, int NW, int S, int UPS>"))
i_hdr_end = max(k for k in range(i_gemv) if L[k].startswith("// ----"))
i_hdr_end = max(k for k in range(i_hdr_end) if L[k].startswith("// ----")) if L[i_hdr_end - 1].startswith("//") else i_hdr_end
hdr = L[:i_gemv]
while hdr and (hdr[-1].startswith("//") or hdr[-1] == ""):
    hdr.pop()
parts += hdr
# 2. block_sum, boundary1, boundary2
i = find(startswith("DEV float block_sum"))
j = find(startswith("// rms(p)*(1+w) over 4096 -> bf16."), i)
parts += [""] + L[i:j]
# 3. boundary_mc (comment block + constants + kernel)
i = find(startswith("constexpr int BND_CTAS"))
while L[i - 1].startswith("//"):
    i -= 1
j = find(startswith("// Routing (every CTA, all tokens), then:"), i)
parts += L[i:j]
# 4. f2ord
parts += [L[find(startswith("DEV uint32_t f2ord"))]]
# 5. wgmma helpers (fence/commit/wait, descriptors, RS wgmma n8..n96)
i = find(startswith("DEV void wg_fence()"))
j = find(startswith("template <int N> DEV void wgmma_dispatch"), i)
parts += [""] + L[i:j]
# 6. tma_2d
i = find(startswith("DEV void tma_2d("))
j = find(lambda l: l == "}", i)
parts += L[i:j + 1]
# 7. get_encode
i = find(startswith("static PFN_cuTensorMapEncodeTiled_v12000 get_encode()"))
j = find(startswith("static void make_maps("), i)
parts += L[i:j]
# 8. wgemm + wgemmc sections
i = find(startswith("DEV void mbar_arrive_cta("))
while L[i - 1].startswith("//"):
    i -= 1
j = find(startswith("constexpr int LS = 8;"), i)
while L[j - 1].startswith("//"):
    j -= 1
parts += L[i:j]
# 9. host wrappers
for sig in ("void boundary1(", "void boundary2(", "void boundary_mc("):
    parts += func_block(sig)
# 10. moeprep + cvt (appended at the end of the old source)
i = find(startswith("// MoE input prep."))
parts += [""] + L[i:]
new_cu = "\n".join(parts) + "\n"
s = s[:m.start(1)] + new_cu + s[m.end(1):]

# CPP declarations + function list
cpp = re.search(r'\nCPP_SRC = """(.*?)"""\n', s, re.S)
keep = ("void wgemmc(", "void wgemm(", "void cvt_bf16(", "void moeprep(", "void boundary1(", "void boundary2(", "void boundary_mc(")
decls, cur = [], None
for line in cpp.group(1).split("\n"):
    if line.startswith("void ") or line.startswith("int64_t "):
        cur = line.startswith(keep)
        if cur:
            decls.append(line)
    elif cur and line.strip():
        decls.append(line)
s = s[:cpp.start(1)] + "\n" + "\n".join(decls) + "\n" + s[cpp.end(1):]
fl = re.search(r'functions=\[("gemv".*?)\],', s, re.S)
s = s[:fl.start(1)] + '"wgemmc", "wgemm", "cvt_bf16", "moeprep", "boundary1", "boundary2", "boundary_mc"' + s[fl.end(1):]
s = s.replace('"muse_layer_v32"', '"muse_layer_v33"').replace('"muse_layer_v32_attn"', '"muse_layer_v33_attn"').replace('"muse_layer_v32_moe"', '"muse_layer_v33_moe"')

# prepare: drop dead packs
for key in ('"qkv_p": _pack(weights["qkv_gate"].contiguous()),', '"o_p": _pack(weights["o"].contiguous()),',
            '"pr_p": _pack(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),',
            '"qkv_t": _pack_tiles(weights["qkv_gate"].contiguous()),',
            '"pr_t": _pack_tiles(torch.cat([weights["pooler"], hi, lo], 0).contiguous()),',
            '"unpooler_p": _pack(weights["unpooler"].contiguous()),'):
    line = "        " + key + "\n"
    assert s.count(line) == 1, key
    s = s.replace(line, "")
s = s.replace("        _RTAB[0] = int(ext.rtab_ints())\n", "")
open(OUT, "w").write(s)
print("wrote", OUT, "CUDA lines", new_cu.count("\n"))
