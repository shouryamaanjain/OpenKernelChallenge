def nopin(c):
    c = c.replace('''            for (int i = 0; i < 4; i++) asm volatile("" : "+r"(A[j][i]) :: "memory");''', '''            for (int i = 0; i < 4; i++) {}''')
    c = c.replace('''        for (int i = 0; i < N / 2; i++) asm volatile("" : "+f"(acc[i]) :: "memory");''', '''        for (int i = 0; i < N / 2; i++) {}''')
    return c
def n32(c):
    c = nopin(c)
    return c.replace('''        else mL_unit<UP, 64>(I, item, block, s_tot, smem, full, empty, gs, out, wgi, w, lane);''', '''        else mL_unit<UP, 32>(I, item, block, s_tot, smem, full, empty, gs, out, wgi, w, lane);''')
def n8only(c):
    c = nopin(c)
    for k in ["16", "32", "64"]:
        c = c.replace(f"mL_unit<UP, {k}>(", "mL_unit<UP, 8>(")
    return c
def lb512(c):
    c = nopin(c)
    return c.replace("__global__ void __launch_bounds__(544, 1)\nmoeL_kernel(", "__global__ void __launch_bounds__(512, 1)\nmoeL_kernel(")
variants = {"base": lambda c: c, "nopin": nopin, "n32": n32, "n8only": n8only, "lb512": lb512}
