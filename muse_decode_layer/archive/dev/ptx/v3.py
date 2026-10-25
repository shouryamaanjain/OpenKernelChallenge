exec(open("dev/ptx/v2.py").read().split("variants =")[0])
LB = "__global__ void __launch_bounds__(544, 1)\nmoeL_kernel("
def lb(n, m):
    def f(c):
        c = arr(c)
        return c.replace(LB, f"__global__ void __launch_bounds__({n}, {m})\nmoeL_kernel(")
    return f
def noprod(c):
    c = arr(c)
    i = c.index("    if (warp == 16) {\n        if (lane == 0) {\n            const size_t ebytes")
    j = c.index("    const int wgi = warp >> 2, w = warp & 3;\n    int s_tot = 0;\n    while (true) {")
    return c[:i] + c[j:]
def noprod_lb512(c):
    return lb(512, 1)(noprod(c)) if False else noprod(c).replace(LB, "__global__ void __launch_bounds__(512, 1)\nmoeL_kernel(")
variants = {"lb128_4": lb(128, 4), "lb256_2": lb(256, 2), "lb512_1": lb(512, 1), "noprod": noprod, "noprod_lb512": noprod_lb512}
