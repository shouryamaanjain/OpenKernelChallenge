"""v222 = v221 + the moe session's CMPCT (v134c: '#pragma unroll 1' on build_pairs7's three runtime-bounded loops and on
the routing-count loop; the compiler had unrolled them into ~30 MATCH.ANY copies) in our copy of their T >= 16 kernel,
compiled into every MoE build (-DCMPCT). usage: python build_v222.py sub_v221.py sub_v222.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
i = s.index('MOE_SRC = r"""'); j = s.index('"""', i + 15)
m = s[i:j]
P = "#ifdef CMPCT\n#pragma unroll 1\n#endif\n"
HAS_CMPCT = "#ifdef CMPCT" in m   # moe v134c sources carry the pragmas already
k0 = m.index("__device__ void build_pairs7(")
k1 = m.index("\n}\n", k0) + 3
f = m[k0:k1]
if not HAS_CMPCT:
    assert f.count("  for (int b = beg; b < end; b += 32) {") == 2 and f.count("    for (int w = 0; w < wi; w++) base += S.wcnt[w][lane];") == 1
    f = f.replace("  for (int b = beg; b < end; b += 32) {", P + "  for (int b = beg; b < end; b += 32) {")
    f = f.replace("    for (int w = 0; w < wi; w++) base += S.wcnt[w][lane];", P + "    for (int w = 0; w < wi; w++) base += S.wcnt[w][lane];")
    m = m[:k0] + f + m[k1:]
    old = "  for (int b = warp * 32; b < npairs; b += NTHREADS) {"
    assert m.count(old) == 1
    m = m.replace(old, P + old)

# the layer's unused sibling paths, compiled out (runtime-dead in every scored call): the unpooler L2 warming of the producer
# warp (_UWARM 0, ~1,400 SASS instructions of unrolled loads) and the moe8 hybrid (_MOEH 0)
s = s[:i] + m + s[j:]
i = s.index('MOE_SRC = r"""'); j = s.index('"""', i + 15)
m = s[i:j]
old = "      if (p.wm_n > 0) {   // layer: the unpooler's first tiles into L2 (its CTAs launch only as these exit)\n"
assert m.count(old) == 1
k0 = m.index(old)
k1 = m.index("    } else if (warp == W_HELP) {", k0)
blk = m[k0:k1]
assert blk.rstrip().endswith("}\n      }") or blk.rstrip().endswith("}"), blk[-200:]
m = m[:k0] + "#ifdef MOE_UWARM\n" + blk + "#endif\n" + m[k1:]
old = "  if (p.amax > 0) {   // layer hybrid: moe8 took the experts with at most amax tokens; their pairs are not local here\n"
assert m.count(old) == 1
k0 = m.index(old)
k1 = m.index("\n  }\n", k0) + 5
m = m[:k0] + "#ifdef MOE_HYB\n" + m[k0:k1] + "#endif\n" + m[k1:]
old = "    if (p.addend) {   // layer hybrid: moe8's experts' share of this token's output\n"
assert m.count(old) == 1
k0 = m.index(old)
els = "    } else {\n#pragma unroll\n      for (int q = 0; q < 16; q++) o[q] = 0.f;\n    }\n"
k1 = m.index(els, k0)
assert k1 - k0 < 800
m = (m[:k0] + "#ifdef MOE_HYB\n" + m[k0:k1] + "    } else {\n#endif\n#pragma unroll\n      for (int q = 0; q < 16; q++) o[q] = 0.f;\n"
     "#ifdef MOE_HYB\n    }\n#endif\n" + m[k1 + len(els):])
old = "  p.amax = (int)amax;\n"
assert m.count(old) == 1
m = m.replace(old, old + "#ifndef MOE_HYB\n  TORCH_CHECK(amax == 0 && addend.numel() == 0, \"moe: hybrid paths are compiled out (MOE_HYB)\");\n#endif\n"
              "#ifndef MOE_UWARM\n  TORCH_CHECK(wm_n == 0, \"moe: unpooler warming is compiled out (MOE_UWARM)\");\n#endif\n")
s = s[:i] + m + s[j:]
old = "['-DMOE_CW', '-DEARLY2',"
assert s.count(old) == 1
s = s.replace(old, "['-DCMPCT', '-DMOE_CW', '-DEARLY2',")
s = re.sub(r'"muse_layer_v221', '"muse_layer_v222', s)

# _MOEV: 1 = these compact builds (default), 0 = the v221 builds (no CMPCT, warming / hybrid paths compiled in)
old = """def _moe_mod(b=0):
    if b not in _moe_builds:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _moe_builds[b] = load_inline("muse_layer_v222_moe" + (f"_b{b}" if b else ""), cpp_sources=MOE_CPP, cuda_sources=MOE_SRC, functions=["moe_forward"],
                                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"] + ['-DCMPCT', '-DMOE_CW', '-DEARLY2', '-DDEPTHF=2', '-DLTOUCH', '-DHTOUCH', '-DDQ_GRAB=1', '-DWMMA16'] + ([f"-DWMAX_NV={b}"] if b else []), verbose=False)
    return _moe_builds[b]
"""
assert s.count(old) == 1
new = """def _moe_mod(b=0, v=None):
    v = _MOEV if v is None else v
    if (b, v) not in _moe_builds:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _moe_builds[(b, v)] = load_inline("muse_layer_v222_moe" + (f"_b{b}" if b else "") + ("" if v else "_v0"), cpp_sources=MOE_CPP, cuda_sources=MOE_SRC, functions=["moe_forward"],
                                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"] + (['-DCMPCT'] if v else ['-DMOE_UWARM', '-DMOE_HYB']) + ['-DMOE_CW', '-DEARLY2', '-DDEPTHF=2', '-DLTOUCH', '-DHTOUCH', '-DDQ_GRAB=1', '-DWMMA16'] + ([f"-DWMAX_NV={b}"] if b else []), verbose=False)
    return _moe_builds[(b, v)]
"""
s = s.replace(old, new)
old = "_M8FIXV = 2 "
assert s.count(old) == 1
s = s.replace(old, "_MOEV = 1   # T >= 16 moe builds: 1 compact (CMPCT, no warming / hybrid paths), 0 the v221 builds\n" + old)

# _MOEWMIXT: WMIX (_MOEWMIX) only for 32 < T <= this (ab59: phase-1 early W2 first won at v16, lost at v32)
old = "((_MOEWMIX if T > 32 else _MOEWMIXS) << 24)"
assert s.count(old) == 3
s = s.replace(old, "((_MOEWMIX if 32 < T <= _MOEWMIXT else _MOEWMIXS if T <= 32 else 0) << 24)")
old = "_MOEWMIXS = 0 "
assert s.count(old) == 1
s = s.replace(old, "_MOEWMIXT = 256   # WMIX applies for 32 < T <= this\n" + old)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
