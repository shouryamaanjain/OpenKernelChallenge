"""v234 = v233 + independent wgmma accumulators in wgemmc too (the 12-bit pooler + router GEMV at T <= 32: four
register sets for the four k16 steps of a unit, summed at the flush). usage: build_v234.py sub_v233.py out.py"""
import re, sys
SRC, OUT = sys.argv[1:3]
s = open(SRC).read()
m = re.search(r'^CUDA_SRC\s*=\s*r?"""', s, re.M)
j = s.index('"""', m.end())
a = s[m.end():j]
k0 = a.index('wgemmc_kernel(const __grid_constant__')
k1 = a.index('static void wgemmc_launch', k0)
w = a[k0:k1]


def rep(old, new, cnt=1):
    global w
    assert w.count(old) == cnt, (old[:80], w.count(old))
    w = w.replace(old, new)


rep("""    float d[TN / 2];
    #pragma unroll
    for (int j = 0; j < TN / 2; j++) d[j] = 0.f;
    int nf = 0;
    auto flush = [&](int rb) { fl_stage<TN>(d, fl, rb, nf++, tid, wg, wi, lane); };
    uint32_t A0[4][4], A1[4][4];""",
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
    };
    uint32_t A0[4][4], A1[4][4];""")
rep("""        for (int k = 0; k < 4; k++) wgmma_rs<TN>(d, A[k], make_desc_k(b0 + k * 32));""",
    """        for (int k = 0; k < 4; k++) wgmma_rs<TN>(dk[k % WGACC], A[k], make_desc_k(b0 + k * 32));""")
a = a[:k0] + w + a[k1:]
s = s[:m.end()] + a + s[j:]
assert s.count('"muse_layer_v233"') == 1
s = s.replace('"muse_layer_v233"', '"muse_layer_v234"')
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
