"""T <= 32 sliding: while the o-proj GEMV waits on the attention (PDL), its consumer warps pull the pooler GEMV's first
weight tiles into L2 with real loads (one 4-byte ld.global.cg per 32-byte sector), so the pooler reads them from L2.
python build_owarm.py base.py out.py tag    (knobs: _OWARM units per pooler CTA (0 off), _OWARM_MAXT)"""
import re, sys

SRC, OUT, TAG = sys.argv[1:4]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:120])
    s = s.replace(old, new)


# kernel params
rep("""wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew) {""",
    """wgemm_kernel(const __grid_constant__ CUtensorMap xmap, const unsigned char* __restrict__ wpk, float* __restrict__ out0,
             float* __restrict__ out1, int T, int N, int K, int N0, int N1, float4* __restrict__ zbuf, int zn4, int prew,
             const unsigned char* __restrict__ wm_base, int wm_U, int wm_G, int wm_skip, int wm_n) {""")
# consumers: warm before their PDL wait
_k0 = s.index("wgemm_kernel(const __grid_constant__ CUtensorMap xmap")
_pat = """    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];"""
_i = s.index(_pat, _k0)
assert _i < s.index("wgemmc_kernel(const __grid_constant__")
s = s[:_i] + """    if (wm_n > 0) {   // the next GEMV's (pooler) first tiles into L2 while the attention runs: pooler CTA pc's units
        unsigned acc = 0;   // [U pc / G + skip, + n), CT_GSTRIDE bytes each, one 4-byte load per 32-byte sector
        const int nsec = wm_n * (CT_GSTRIDE / 32);
        for (int pc = blockIdx.x; pc < wm_G; pc += gridDim.x) {
            const unsigned* pw = (const unsigned*)(wm_base + ((long)wm_U * pc / wm_G + wm_skip) * (long)CT_GSTRIDE);
            for (int s0 = tid; s0 < nsec; s0 += 256 * 8) {
                unsigned v[8];
                #pragma unroll
                for (int j = 0; j < 8; j++) {
                    const int s1 = s0 + j * 256;
                    v[j] = 0;
                    if (s1 < nsec) asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v[j]) : "l"(pw + 8 * s1));
                }
                #pragma unroll
                for (int j = 0; j < 8; j++) acc ^= v[j];
            }
        }
        if (acc == 0x9E3779B9u && zbuf != nullptr && zn4 == -1) zbuf[0].x = 0.f;   // never: keeps the loads
    }
    PDL_WAIT();
    const int wg = warp >> 2, wi = warp & 3;
    float d[TN / 2];""" + s[_i + len(_pat):]
# CT_GSTRIDE must be visible in wgemm_kernel: it is defined later (wgemmc section) -> forward constant
rep("template <int TN> constexpr int fl_bytes() { return 32 + TN * FSTR * 4; }",
    "template <int TN> constexpr int fl_bytes() { return 32 + TN * FSTR * 4; }\nconstexpr int CT_GSTRIDE_W = 13312;   // = CT_GSTRIDE (wgemmc tile stride), used by the o-proj's warming")
s = s.replace("wm_base + ((long)wm_U * pc / wm_G + wm_skip) * (long)CT_GSTRIDE);", "wm_base + ((long)wm_U * pc / wm_G + wm_skip) * (long)CT_GSTRIDE_W);")
s = s.replace("const int nsec = wm_n * (CT_GSTRIDE / 32);", "const int nsec = wm_n * (CT_GSTRIDE_W / 32);")
# launcher + host
rep("""                         float4* zp, int zn4, int prew, int grid = 132) {""",
    """                         float4* zp, int zn4, int prew, int grid = 132, const unsigned char* wm_base = nullptr, int wm_U = 0,
                         int wm_G = 0, int wm_skip = 0, int wm_n = 0) {""")
rep("    launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew);",
    "    launch_pdl(k, dim3(grid), dim3(320), sm, at::cuda::getCurrentCUDAStream(), xm, wpk, o0, o1, T, N, K, N0, N1, zp, zn4, prew,\n               wm_base, wm_U, wm_G, wm_skip, wm_n);")
old_host = s[s.index("void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,\n           int64_t prew) {"):]
old_host = old_host[:old_host.index("\n}\n") + 3]
new_host = old_host.replace("void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,\n           int64_t prew) {",
                            "void wgemmw(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,\n           int64_t prew, torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_skip, int64_t wm_n) {\n    const unsigned char* wmb = wm_n > 0 ? (const unsigned char*)wm.data_ptr() : nullptr;")
for a, b in (("(int)prew, grid);", "(int)prew, grid, wmb, (int)wm_U, (int)wm_G, (int)wm_skip, (int)wm_n);"),
             ("(int)prew);", "(int)prew, 132, wmb, (int)wm_U, (int)wm_G, (int)wm_skip, (int)wm_n);")):
    new_host = new_host.replace(a, b)
s = s.replace(old_host, old_host + "\n" + new_host)
rep("void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);",
    "void wgemm(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf, int64_t prew);\n"
    "void wgemmw(torch::Tensor wpk, torch::Tensor x, torch::Tensor out0, torch::Tensor out1, int64_t N, int64_t N0, int64_t N1, torch::Tensor zbuf,\n           int64_t prew, torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_skip, int64_t wm_n);")
rep('functions=["wgemmc", "wgemm", ', 'functions=["wgemmc", "wgemm", "wgemmw", ')
# python: knob + call (T <= 32 sliding)
rep("\ndef kernel_fn(data, st):\n", "\n_OWARM = 20      # units (13 KB tiles) per pooler CTA warmed into L2 by the o-proj during the attention (0: off)\n_OWARM_MAXT = 32\n\ndef kernel_fn(data, st):\n")
rep("""        ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], (10 if og_ else _OPREW) | ((_ODELAY << 16) if (T <= 8 and window) else 0) | (og_ << 24))""",
    """        if _OWARM and window and T <= _OWARM_MAXT:
            ext.wgemmw(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], (10 if og_ else _OPREW) | ((_ODELAY << 16) if (T <= 8 and window) else 0) | (og_ << 24),
                       st["pr_c"][0], (D_EXPERT + 2 * N_EXPERTS) // 128 * (HIDDEN // 64), 132, _PREW, _OWARM)
        else:
            ext.wgemm(st["o_t"], og, a, a, HIDDEN, HIDDEN, 1, _NOZERO[0], (10 if og_ else _OPREW) | ((_ODELAY << 16) if (T <= 8 and window) else 0) | (og_ << 24))""")
s = re.sub(r'"muse_layer_v\d+(_attn|_moe)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
