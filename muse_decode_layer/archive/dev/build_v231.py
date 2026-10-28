"""v231 = v230 + a shared-memory carveout preference on the qkv GEMV launches (knob _QCARVE, percent; -1 = the
driver's choice). A kernel with a small shared-memory footprint gets a small carveout on its SMs, and its PDL successor
cannot co-reside there until those SMs drain: the layer's qkv GEMV (rd: 8-17 KB / CTA; mk) ran with the default, so the
sliding attention's CTAs (~80 KB each) launched only as the GEMV finished and their pre-wait page-table / KV gathers
never overlapped it (local per-CTA stamps: d16 sliding entry median 10.5 us after the first attention CTA; with
carveout 100: 0.5 us, post-wait 9.2 -> 6.9 us; d1 sliding: the attention now starts at the layer's start).
The preference is a launch attribute (cudaLaunchAttributePreferredSharedMemoryCarveout), so each captured graph node
carries its own value. usage: python build_v231.py sub_v230.py sub_v231.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()


def src_block(name):
    m = re.search(r'^' + name + r'\s*=\s*r?"""', s, re.M)
    return m.end(), s.index('"""', m.end())


CARVE_ATTR = ("if ({g} >= 0) {{ {arr}[{i}].id = cudaLaunchAttributePreferredSharedMemoryCarveout; "
              "{arr}[{i}].val.sharedMemCarveout = (unsigned){g}; {cfg}.numAttrs = {n}; }}")

# ---- UK (rd / wq): static preference + setter; rd launch paths
i, j = src_block("UK_SRC")
a = s[i:j]
head = "static int g_uk_carve = -1;   // layer: shared-memory carveout preference of the next rd launches (-1: driver's)\n" \
       "void uk_set_carve(int64_t c) { g_uk_carve = (int)c; }\n"
k = a.index("void rd_run(")
a = a[:k] + head + a[k:]
old = "cudaLaunchAttribute a1[1];"
assert a.count(old) == 1
a = a.replace(old, "cudaLaunchAttribute a1[2];")
old = "l1.attrs = a1; l1.numAttrs = 1;"
assert a.count(old) == 1
a = a.replace(old, old + " " + CARVE_ATTR.format(g="g_uk_carve", arr="a1", i=1, cfg="l1", n=2))
old = "cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;"
assert a.count(old) == 2
a = a.replace(old, "cudaLaunchAttribute at[2]; at[0].id = cudaLaunchAttributeClusterDimension;")
old = "lc.attrs = at; lc.numAttrs = 1;"
assert a.count(old) == 2
a = a.replace(old, old + " " + CARVE_ATTR.format(g="g_uk_carve", arr="at", i=1, cfg="lc", n=2))
old = "if (cs == 1) { kf<<<strips / wr_, wk * wr_ * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; }"
assert a.count(old) == 1
a = a.replace(old, "if (cs == 1) { if (g_uk_carve < 0) { kf<<<strips / wr_, wk * wr_ * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; } "
              "cudaLaunchConfig_t l0 = {}; l0.gridDim = dim3((unsigned)(strips / wr_)); l0.blockDim = dim3(wk * wr_ * 32); l0.dynamicSmemBytes = smem; "
              "l0.stream = st; cudaLaunchAttribute a0[1]; a0[0].id = cudaLaunchAttributePreferredSharedMemoryCarveout; "
              "a0[0].val.sharedMemCarveout = (unsigned)g_uk_carve; l0.attrs = a0; l0.numAttrs = 1; "
              "cudaLaunchKernelEx(&l0, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; }")
s = s[:i] + a + s[j:]

# ---- PJ (sk16 / sk18 / mk): static preference + setter; the cluster launch paths (mk) carry it
i, j = src_block("PJ_SRC")
b = s[i:j]
head = "static int g_pj_carve = -1;   // layer: shared-memory carveout preference of the next mk launches (-1: driver's)\n" \
       "void pj_set_carve(int64_t c) { g_pj_carve = (int)c; }\n"
k = b.index("void mk_run(")
b = b[:k] + head + b[k:]
old = "cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;"
assert b.count(old) == 5
b = b.replace(old, "cudaLaunchAttribute at[2]; at[0].id = cudaLaunchAttributeClusterDimension;")
old = "lc.attrs = at; lc.numAttrs = 1;"
assert b.count(old) == 5
b = b.replace(old, old + " " + CARVE_ATTR.format(g="g_pj_carve", arr="at", i=1, cfg="lc", n=2))
s = s[:i] + b + s[j:]

# ---- host declarations / exports
for cpp, decl in (("UK_CPP", "void uk_set_carve(int64_t c);\n"), ("PJ_CPP", "void pj_set_carve(int64_t c);\n")):
    m = re.search(r'^' + cpp + r'\s*=\s*r?"""', s, re.M)
    assert m, cpp
    jj = s.index('"""', m.end())
    s = s[:jj] + decl + s[jj:]
old = 'functions=["rd_run", "wq_run"]'
assert s.count(old) == 1
s = s.replace(old, 'functions=["rd_run", "wq_run", "uk_set_carve"]')
old = 'functions=["sk16_run", "mk_run", "sk18_run"]'
assert s.count(old) == 1
s = s.replace(old, 'functions=["sk16_run", "mk_run", "sk18_run", "pj_set_carve"]')

# ---- kernel_fn: the preference right before the qkv GEMV (T <= 32), back to the default after it
old = """        if _QRD and T <= 16 and "uk_q8_units" in st:
            _uk_qkv(st, data["attn_input"], qkv_bf)
        else:
            _pj_qkv(st, data["attn_input"], qkv_bf)"""
assert s.count(old) == 1, s.count(old)
s = s.replace(old, """        if _QRD and T <= 16 and "uk_q8_units" in st:
            _uk_mod().uk_set_carve(_QCARVE)
            _uk_qkv(st, data["attn_input"], qkv_bf)
            _uk_mod().uk_set_carve(-1)
        else:
            _proj_mod().pj_set_carve(_QCARVE)
            _pj_qkv(st, data["attn_input"], qkv_bf)
            _proj_mod().pj_set_carve(-1)""")
old = "_QRD = int(os.environ.get(\"MUSE_QRD\", \"1\"))"
assert s.count(old) == 1
s = s.replace(old, "_QCARVE = 100   # T <= 32: shared-memory carveout preference (percent) of the qkv GEMV launch (-1: driver's)\n" + old)
s = re.sub(r'"muse_layer_v230', '"muse_layer_v231', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
