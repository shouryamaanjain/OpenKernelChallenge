# debug build: per-CTA stamps in the z-mode unpooler (wgemmz): entry, PDL-wait return (warp 8), consumers done.
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:80], s.count(old))
    s = s.replace(old, new)
# device buffer + reader
rep("template <int TN, int S, bool ZM = false>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel(",
    "__device__ long long g_zdbg[4 * 132];\nDEV long long zgt() { long long t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t) :: \"memory\"); return t; }\n"
    "template <int TN, int S, bool ZM = false>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel(")
rep("""constexpr bool zm = ZM;
if (tid == 0) {
for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), zm ? 2 : 1);""",
    """constexpr bool zm = ZM;
if (zm && tid == 0) g_zdbg[blockIdx.x] = zgt();
if (tid == 0) {
for (int i = 0; i < S; i++) { mbar_init(smem_u32(&full[i]), zm ? 2 : 1);""")
rep("""PDL_WAIT();
if (lane == 0) PDL_TRIGGER();
const int idc = c < T ? __ldcg(zids + c) : -1;""",
    """PDL_WAIT();
if (lane == 0) { PDL_TRIGGER(); g_zdbg[132 + blockIdx.x] = zgt(); }
const int idc = c < T ? __ldcg(zids + c) : -1;""")
rep("""wg_wait<0>();
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
flush(rb);
}
}
static void make_map_rows(""",
    """wg_wait<0>();
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
flush(rb);
}
if (zm && tid == 0) g_zdbg[264 + blockIdx.x] = zgt();
}
static void make_map_rows(""")
rep("int g_lc_pending = 0;\n", "int g_lc_pending = 0;\ntorch::Tensor zdbg_read() { auto t = torch::empty({4 * 132}, torch::dtype(torch::kInt64)); cudaMemcpyFromSymbol(t.data_ptr<int64_t>(), g_zdbg, sizeof(long long) * 4 * 132); return t; }\n")
rep('CPP_SRC = """\n', 'CPP_SRC = """\ntorch::Tensor zdbg_read();\n')
rep('functions=["wgemmc", ', 'functions=["zdbg_read", "wgemmc", ')
rep('_ext = load_inline("muse_layer_v384"', '_ext = load_inline("muse_layer_v384zdbg"')
open(out, "w").write(s)
print(out, len(s))
