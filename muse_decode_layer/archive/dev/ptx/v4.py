exec(open("dev/ptx/v2.py").read().split("variants =")[0])
def nowait(c):
    c = arr(c)
    return c.replace("            mbar_wait(smem_u32(&full[slot]), (s_tot / LS) & 1);\n            const uint32_t sb = sbase + slot * L_STG;", "            const uint32_t sb = sbase + slot * L_STG;")
def waitout(c):
    c = arr(c)
    c = c.replace("            mbar_wait(smem_u32(&full[slot]), (s_tot / LS) & 1);\n            const uint32_t sb = sbase + slot * L_STG;", "            const uint32_t sb = sbase + slot * L_STG;")
    return c.replace("    for (int q = 0; q < 64; q += 2) {\n        #pragma unroll\n        for (int qq = 0; qq < 2; qq++) {",
                     "    for (int q = 0; q < 64; q += 2) {\n        mbar_wait(smem_u32(&full[s_tot % LS]), (s_tot / LS) & 1);\n        mbar_wait(smem_u32(&full[(s_tot + 1) % LS]), ((s_tot + 1) / LS) & 1);\n        #pragma unroll\n        for (int qq = 0; qq < 2; qq++) {")
def nowait1(c):
    c = arr(c)
    return c.replace("            wg_wait<1>();\n            if ((q + qq) > 0", "            wg_wait<0>();\n            if ((q + qq) > 0")
variants = {"nowait": nowait, "waitout": waitout, "wait0": nowait1}
