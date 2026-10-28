"""v233 = v232 + independent wgmma accumulators in wgemm (o-proj at T <= 32, T <= 8 unpooler): the four k16 steps of a
unit accumulate into four register sets (summed at the flush) instead of one, so a warpgroup's n8..n32 wgmmas are no
longer one serial chain (local phase stamps, d1 sliding: 9 units x 4 dependent m64n8k16 took ~2 us after the data
landed). Knob _WGACC (template parameter NA: 1 = old chain, 4 = independent). usage: build_v233.py sub_v232.py out.py"""
import re, sys
SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
m = re.search(r'^CUDA_SRC\s*=\s*r?"""', s, re.M)
j = s.index('"""', m.end())
a = s[m.end():j]
k0 = a.index('wgemm_kernel(const __grid_constant__ CUtensorMap xmap')
k1 = a.index('static void make_map_rows', k0)
w = a[k0:k1]


def rep(old, new, cnt=1):
    global w
    assert w.count(old) == cnt, (old[:80], w.count(old))
    w = w.replace(old, new)


rep("""    float d[TN / 2];
    #pragma unroll
    for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    int nf = 0;
    auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };""",
    """    // WGACC independent accumulator sets (k16 step k -> set k % WGACC), summed at the flush
    float dk[WGACC][TN / 2];
    #pragma unroll
    for (int q = 0; q < WGACC; q++)
        #pragma unroll
        for (int j = 0; j < TN / 2; j++) dk[q][j] = 0.f;
    int nf = 0;
    auto flush = [&](int rb) {
        #pragma unroll
        for (int q = 1; q < WGACC; q++)
            #pragma unroll
            for (int j = 0; j < TN / 2; j++) { dk[0][j] += dk[q][j]; dk[q][j] = 0.f; }
        fl_stage<TN>(dk[0], fl, rb, nf++, tid, wg, wi, lane);
    };""")
rep("""            for (int k = 0; k < 4; k++) WGS<TN>::mma(d, make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));""",
    """            for (int k = 0; k < 4; k++) WGS<TN>::mma(dk[k % WGACC], make_desc_k(a0 + k * 32), make_desc_k(b0 + k * 32));""")
a = a[:k0] + w + a[k1:]
# the accumulator count: a compile-time constant of the module
a = a.replace("template <int TN, int S, bool ZM = false>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel(",
              "#ifndef WGACC\n#define WGACC 4\n#endif\ntemplate <int TN, int S, bool ZM = false>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel(", 1)
assert "#define WGACC 4" in a
s = s[:m.end()] + a + s[j:]
assert s.count('"muse_layer_v232"') == 1
s = s.replace('"muse_layer_v232"', '"muse_layer_v233"')   # only the main module changed
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
