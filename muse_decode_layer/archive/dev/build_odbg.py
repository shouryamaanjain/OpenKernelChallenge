# debug build: per-CTA entry / PDL-wait (producer) / consumers-done stamps in the plain wgemm when K == 1024 (o-proj)
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:90], s.count(old))
    s = s.replace(old, new)
rep("template <int TN, int S, bool ZM = false, int ZMU = 4>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel(",
    "__device__ long long g_odbg[4 * 132];\nDEV long long ogt() { long long t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t) :: \"memory\"); return t; }\n"
    "template <int TN, int S, bool ZM = false, int ZMU = 4>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel(")
rep("""constexpr bool zm = ZM;
if (tid == 0) {""", """constexpr bool zm = ZM;
if (!zm && K == 1024 && tid == 0 && blockIdx.x < 132) g_odbg[blockIdx.x] = ogt();
if (tid == 0) {""")
rep("""PDL_WAIT();
PDL_TRIGGER();
if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);
if ((prew >> 23) & 1) {   // v421 XFIRST""", """PDL_WAIT();
PDL_TRIGGER();
if (!zm && K == 1024 && blockIdx.x < 132) g_odbg[132 + blockIdx.x] = ogt();
if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);
if ((prew >> 23) & 1) {   // v421 XFIRST""")
rep("""wg_wait<0>();
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
flush(rb);
}
}
static void make_map_rows(""", """wg_wait<0>();
if ((tid & 127) == 0) mbar_arrive_cta(smem_u32(&empty[(i - 1) % S]));
flush(rb);
}
if (!zm && K == 1024 && tid == 0 && blockIdx.x < 132) g_odbg[264 + blockIdx.x] = ogt();
}
static void make_map_rows(""")
rep("int g_lc_pending = 0;\n", "int g_lc_pending = 0;\ntorch::Tensor odbg_read() { auto t = torch::empty({4 * 132}, torch::dtype(torch::kInt64)); cudaMemcpyFromSymbol(t.data_ptr<int64_t>(), g_odbg, sizeof(long long) * 4 * 132); return t; }\n")
rep('CPP_SRC = """\n', 'CPP_SRC = """\ntorch::Tensor odbg_read();\n')
rep('functions=["wgemmc", ', 'functions=["odbg_read", "wgemmc", ')
rep('_ext = load_inline("muse_layer_v384"', '_ext = load_inline("muse_layer_v384odbg"')
open(out, "w").write(s)
print(out, len(s))
