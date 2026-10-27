"""Make the T = 1 combine fold's z-mode (build_v179.py) a compile-time template parameter of wgemm_kernel and
bnd4_kernel. As a runtime branch its registers were allocated in every instantiation: wgemm_kernel 48 -> 152 and
bnd4_kernel<1, false> 60 -> 148 registers (cuobjdump -res-usage, v177 vs v180), which costs the o-proj / boundary
kernels their co-residency with the kernels around them (ab33: d32 -1% in every v180 variant).
python fix_zm_tmpl.py layer.py out.py tag"""
import re, sys

SRC, OUT, TAG = sys.argv[1:4]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


rep("""template <int TN, int S>
__global__ void __launch_bounds__(320, 1)
wgemm_kernel(""", """template <int TN, int S, bool ZM = false>
__global__ void __launch_bounds__(320, 1)
wgemm_kernel(""")
rep("    const bool zm = zr != nullptr;\n", "    constexpr bool zm = ZM;   // z-mode at compile time: the normal instantiations keep their registers\n")
rep("        if (zm) {   // all lanes: build the B tiles", "        if constexpr (zm) {   // all lanes: build the B tiles")
rep("        if (zm) {   // z-mode: only the local routes' columns carry data", "        if constexpr (zm) {   // z-mode: only the local routes' columns carry data")
rep("        if (lane == 0 && zm) {   // z-mode: every unit's weight tile", "        if (zm && lane == 0) {   // z-mode: every unit's weight tile")
rep("""template <int TN, int S>
static void wgemm_launch(""", """template <int TN, int S, bool ZM = false>
static void wgemm_launch(""")
rep("    auto k = wgemm_kernel<TN, S>;\n    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n    launch_pdl(k, dim3(grid), dim3(320)",
    "    auto k = wgemm_kernel<TN, S, ZM>;\n    cudaFuncSetAttribute(k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)sm);\n    launch_pdl(k, dim3(grid), dim3(320)")
rep("    wgemm_launch<8, 6>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, nullptr, 0, pr, 132,",
    "    wgemm_launch<8, 6, true>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, nullptr, 0, pr, 132,")
# bnd4
rep("""template <int TPC, bool BF = false>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(256) bnd4_kernel(""", """template <int TPC, bool BF = false, bool ZM = false>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(256) bnd4_kernel(""")
rep("""    int idv[8]; float wv[8];
    if (zY != nullptr) {""", """    int idv[8]; float wv[8];
    if constexpr (ZM) {""")
rep("    if (zY != nullptr) {   // T = 1 (TPC 1): token t0's eight slots", "    if constexpr (ZM) {   // T = 1 (TPC 1): token t0's eight slots")
rep("""        for (int k = 0; k < 8; k++) bv[0][k] *= gv[k];
    } else
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        if (t0 + j < T && hb) {""", """        for (int k = 0; k < 8; k++) bv[0][k] *= gv[k];
    } else {
    #pragma unroll
    for (int j = 0; j < TPC; j++) {
        if (t0 + j < T && hb) {""")
rep("""            #pragma unroll
            for (int k = 0; k < 8; k++) bv[j][k] = 0.f;
        }
    }
    float m[TPC * 4];""", """            #pragma unroll
            for (int k = 0; k < 8; k++) bv[j][k] = 0.f;
        }
    }
    }
    float m[TPC * 4];""")
rep("    if (zY != nullptr && rank == 0 && tid < 8 * TPC && t0 + tid / 8 < T) zss[",
    "    if (ZM && rank == 0 && tid < 8 * TPC && t0 + tid / 8 < T) zss[")
rep("    launch_pdl(bnd4_kernel<1, false>, grid, dim3(256), 0, st, Y.data_ptr<float>(),",
    "    launch_pdl(bnd4_kernel<1, false, true>, grid, dim3(256), 0, st, Y.data_ptr<float>(),")
s = re.sub(r'"muse_layer_v\d+[a-z]*(_\w+)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"' if m.group(1) != "_pj" else m.group(0), s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
