"""o-proj (plain wgemm, K == 1024) per-CTA stamps for the Nov 3 layout: entry / producer post-wait / consumer first stage /
consumers done / drain done.  usage: python dev/build_odbg2.py in.py out.py"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:90], s.count(old))
    s = s.replace(old, new)
rep("template <int TN, int S, bool ZM = false, int ZMU = 4>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel(",
    "__device__ long long g_odbg[30 * 132];\nDEV long long ogt() { long long t; asm volatile(\"mov.u64 %0, %%globaltimer;\" : \"=l\"(t) :: \"memory\"); return t; }\n"
    "template <int TN, int S, bool ZM = false, int ZMU = 4>\n__global__ void __launch_bounds__(320, 1)\nwgemm_kernel(")
rep("""constexpr bool zm = ZM;
__shared__ int s_unp[2];   // v448: [0] next pre-wait tile to claim, [1] unpace flag
if (tid == 0) {""", """constexpr bool zm = ZM;
__shared__ int s_unp[2];   // v448: [0] next pre-wait tile to claim, [1] unpace flag
const bool odb = !zm && K == 1024 && blockIdx.x < 132;
if (odb && tid == 0) g_odbg[blockIdx.x] = ogt();
if (tid == 0) {""")
rep("""PDL_WAIT();
PDL_TRIGGER();
if (pdec && (cdr & 2)) *(volatile int*)&s_unp[1] = 1;   // v448 UNPACE
if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);
if ((prew >> 23) & 1) {   // v421 XFIRST""", """PDL_WAIT();
PDL_TRIGGER();
if (odb) g_odbg[132 + blockIdx.x] = ogt();
if (pdec && (cdr & 2)) *(volatile int*)&s_unp[1] = 1;   // v448 UNPACE
if (pcap)
for (int i = 0; i < nw0; i++) mbar_expect_tx(smem_u32(&full[i]), TN * 128);
if ((prew >> 23) & 1) {   // v421 XFIRST""")
rep("""mbar_wait(smem_u32(&full[slot]), (i / S) & 1);
const uint32_t a0 = smem_u32(smem + slot * STG) + wg * 64 * 128;""", """if (odb && i < 10 && tid == 0) g_odbg[(17 + i) * 132 + blockIdx.x] = ogt();
mbar_wait(smem_u32(&full[slot]), (i / S) & 1);
if (odb && i == 0 && tid == 0) g_odbg[264 + blockIdx.x] = ogt();
if (odb && i < 10 && tid == 0) g_odbg[(5 + i) * 132 + blockIdx.x] = ogt();
const uint32_t a0 = smem_u32(smem + slot * STG) + wg * 64 * 128;""")
rep("""if ((cdr & 1) && !zm && u >= u1) fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1);
else flush(rb);
}
}
static void make_map_rows(""", """if ((cdr & 1) && !zm && u >= u1) fl_last<TN>(d, fl, rb, nf++, tid, wg, wi, lane, out0, out1, T, N0, N1);
else flush(rb);
}
if (odb && tid == 0) g_odbg[396 + blockIdx.x] = ogt();
}
static void make_map_rows(""")
rep("""if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1 - (((cdr & 1) && !zm) ? 1 : 0), out0, out1, T, N0, N1, lane, cm);
return;""", """if (nu > 0) fl_drain<TN>(fl, (u1 - 1) / KC - u0 / KC + 1 - (((cdr & 1) && !zm) ? 1 : 0), out0, out1, T, N0, N1, lane, cm);
if (odb && lane == 0) g_odbg[528 + blockIdx.x] = ogt();
return;""")
rep("""__syncwarp();
PDL_WAIT();
for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
unsigned long long cm = ~0ull;""", """__syncwarp();
if (odb && lane == 0) g_odbg[15 * 132 + blockIdx.x] = ogt();
PDL_WAIT();
if (odb && lane == 0) g_odbg[16 * 132 + blockIdx.x] = ogt();
for (int i = blockIdx.x * 32 + lane; i < zn4; i += gridDim.x * 32) zbuf[i] = make_float4(0.f, 0.f, 0.f, 0.f);
unsigned long long cm = ~0ull;""")
rep("int g_lc_pending = 0;\n", "int g_lc_pending = 0;\ntorch::Tensor odbg_read() { auto t = torch::empty({30 * 132}, torch::dtype(torch::kInt64)); cudaMemcpyFromSymbol(t.data_ptr<int64_t>(), g_odbg, sizeof(long long) * 30 * 132); return t; }\n")
rep('CPP_SRC = """\n', 'CPP_SRC = """\ntorch::Tensor odbg_read();\n')
rep('functions=["cdr_set", ', 'functions=["odbg_read", "cdr_set", ')
rep('_ext = load_inline("muse_layer_v384"', '_ext = load_inline("muse_layer_v384odbg4"')
open(out, "w").write(s)
print(out, len(s))
