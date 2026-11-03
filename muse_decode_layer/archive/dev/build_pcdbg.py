# debug build: per-CTA entry / PDL-wait / consumers-done stamps in wgemmc (pooler etc.) -> g_pdbg[4][132] (last call)
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:90], s.count(old))
    s = s.replace(old, new)
rep("template <int TN, int S, bool MS = false>\n__global__ void __launch_bounds__(320, 1)\nwgemmc_kernel(",
    "__device__ long long g_pdbg[4 * 132];\nDEV long long pgt() { long long t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t) :: \"memory\"); return t; }\n"
    "template <int TN, int S, bool MS = false>\n__global__ void __launch_bounds__(320, 1)\nwgemmc_kernel(")
rep("""const int npre_ = nu < S ? nu : S, nw0_ = npre_ < (prew & 0xff) ? npre_ : (prew & 0xff);
if (tid == 0) {
for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), MS ? 8 : 2); mbar_init(smem_u32(&wfull[i]), 1); }""",
"""const int npre_ = nu < S ? nu : S, nw0_ = npre_ < (prew & 0xff) ? npre_ : (prew & 0xff);
if (tid == 0 && N == 4608) g_pdbg[blockIdx.x] = pgt();
if (tid == 0) {
for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), 1); mbar_init(smem_u32(&empty[i]), MS ? 8 : 2); mbar_init(smem_u32(&wfull[i]), 1); }""")
rep("""run(UP + r0, UP + r1);
run(u0, u1);
}""", """if (tid == 0 && N == 4608) g_pdbg[132 + blockIdx.x] = pgt();
run(UP + r0, UP + r1);
run(u0, u1);
if (tid == 0 && N == 4608) g_pdbg[264 + blockIdx.x] = pgt();
}""")
rep("int g_lc_pending = 0;\n", "int g_lc_pending = 0;\ntorch::Tensor pdbg_read() { auto t = torch::empty({4 * 132}, torch::dtype(torch::kInt64)); cudaMemcpyFromSymbol(t.data_ptr<int64_t>(), g_pdbg, sizeof(long long) * 4 * 132); return t; }\n")
rep('CPP_SRC = """\n', 'CPP_SRC = """\ntorch::Tensor pdbg_read();\n')
rep('functions=["wgemmc", ', 'functions=["pdbg_read", "wgemmc", ')
rep('_ext = load_inline("muse_layer_v384"', '_ext = load_inline("muse_layer_v384pdbg"')
open(out, "w").write(s)
print(out, len(s))
