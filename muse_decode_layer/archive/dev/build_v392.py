"""v392 = v391 + UVE (knob _UVE, default 1): the T <= 16 full unpooler (rd, MT 2, ST 2, WK 4, CS 1) on the proj session's
VE escape format with WR 2 (code VE | WR2 | 49 = 8390705, their m=16 pick minus the UN2 / VEE bits our copy lacks)
instead of code 49 with the older escape plan.
usage: python dev/build_v392.py SRC(v391) OUT"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rep("#define RD_XLIST RDKC(2, 2, 4, 1, 2, 16) RDX(1, 1, 16, 1, 8, 8388837) RDX(2, 1, 4, 4, 8, 8438883) RDX(1, 1, 16, 1, 8, 9007199263129829)",
    "#define RD_XLIST RDKC(2, 2, 4, 1, 2, 16) RDX(1, 1, 16, 1, 8, 8388837) RDX(2, 1, 4, 4, 8, 8438883) RDX(1, 1, 16, 1, 8, 9007199263129829) RDX(2, 2, 4, 1, 16, 8390705)")
rep("""    st["uk_rd_esc"] = pr_[:, :16].contiguous().to(dev)
""", """    st["uk_rd_esc"] = pr_[:, :16].contiguous().to(dev)
    if _UVE:
        st["uk_rdve_units"] = comp["units"][:S].view(S // 2, 2, 1, 4, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * 4, 1536).contiguous()
        st["uk_rdve_esc"] = _uk_plan_rd_ve(S, KB, 4, 1, rows, cols, hb, lb, 2).to(dev)
""")
rep("""    if m <= 16:
        _uk_mod().rd_run(st["uk_rd_units"], x, out, st["uk_rd_esc"], st["uk_KB"], st["uk_base"], 2, 2, 4, 1, 1, 49)""",
    """    if m <= 16 and _UVE and "uk_rdve_units" in st:
        _uk_mod().rd_run(st["uk_rdve_units"], x, out, st["uk_rdve_esc"], st["uk_KB"], st["uk_base"], 2, 2, 4, 1, 1, 8390705)
    elif m <= 16:
        _uk_mod().rd_run(st["uk_rd_units"], x, out, st["uk_rd_esc"], st["uk_KB"], st["uk_base"], 2, 2, 4, 1, 1, 49)""")
rep("_OGRID8 = int(os.environ.get(\"MUSE_OGRID8\", \"132\"))   # v391: 1 < T <= 8 sliding o-proj grid\n",
    "_OGRID8 = int(os.environ.get(\"MUSE_OGRID8\", \"132\"))   # v391: 1 < T <= 8 sliding o-proj grid\n"
    "_UVE = int(os.environ.get(\"MUSE_UVE\", \"1\"))   # v392: T <= 16 unpooler rd on the VE escape format (WR 2)\n")

old_l = "if (cs == 1) { if (g_uk_carve < 0) { kf<<<strips / wr_, wk * wr_ * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; } cudaLaunchConfig_t l0 = {}; l0.gridDim = dim3((unsigned)(strips / wr_)); l0.blockDim = dim3(wk * wr_ * 32); l0.dynamicSmemBytes = smem; l0.stream = st; cudaLaunchAttribute a0[1]; a0[0].id = cudaLaunchAttributePreferredSharedMemoryCarveout; a0[0].val.sharedMemCarveout = (unsigned)g_uk_carve; l0.attrs = a0; l0.numAttrs = 1; cudaLaunchKernelEx(&l0, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; }"
new_l = "if (cs == 1) { cudaLaunchConfig_t l0 = {}; l0.gridDim = dim3((unsigned)(strips / wr_)); l0.blockDim = dim3(wk * wr_ * 32); l0.dynamicSmemBytes = smem; l0.stream = st; cudaLaunchAttribute a0[2]; a0[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a0[0].val.programmaticStreamSerializationAllowed = 1; l0.attrs = a0; l0.numAttrs = 1; if (g_uk_carve >= 0) { a0[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout; a0[1].val.sharedMemCarveout = (unsigned)g_uk_carve; l0.numAttrs = 2; } cudaLaunchKernelEx(&l0, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; }"
assert s.count(old_l) == 1, s.count(old_l)
s = s.replace(old_l, new_l)
s = s.replace('"muse_layer_v388_uk"', '"muse_layer_v392_uk"')
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s))
