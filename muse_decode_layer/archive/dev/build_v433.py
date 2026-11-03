# v433 ZFL (z-mode unpooler front-loading, T <= 8 with UCZ): the unpooler's CTAs start in blockIdx order as moe8's CTAs
# exit (local stamps: spread 6.7 us, the last CTA enters at the moe8-done PDL release), so the late CTAs' U tiles were
# loaded on the critical path. With zk = (prew >> 24) & 0xff > 0, CTA b takes units [b zk, (b + 1) zk) (front-loaded:
# the first ceil(U / zk) CTAs do all the work, the rest only drain / zero); MU = ZMU (template) units per CTA, the post
# weights (pw) staged in shared memory before the PDL wait instead of registers. Knob _UZK (0 = old split).
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:90], s.count(old))
    s = s.replace(old, new)
lines = s.split("\n")
# 1. wgemm_kernel template (the one right before "wgemm_kernel(")
i = next(k for k, l in enumerate(lines) if l.startswith("wgemm_kernel(const __grid_constant__ CUtensorMap xmap"))
assert lines[i - 2] == "template <int TN, int S, bool ZM = false>", lines[i - 2]
lines[i - 2] = "template <int TN, int S, bool ZM = false, int ZMU = 4>"
s = "\n".join(lines)
# 2. unit split
rep("""const int KC = K / 64, RB = N / 128;
const int U = RB * KC;
const int u0 = (int)((long)U * blockIdx.x / gridDim.x), u1 = (int)((long)U * (blockIdx.x + 1) / gridDim.x);
const int nu = u1 - u0;
const int pcap = (prew >> 8) & 0x7f;
const int pdec = (prew >> 15) & 1;
const int npre_ = nu < S ? nu : S, nw0_ = npre_ < (prew & 0xff) ? npre_ : (prew & 0xff);
constexpr bool zm = ZM;""",
"""const int KC = K / 64, RB = N / 128;
const int U = RB * KC;
const int zk_ = ZM ? ((prew >> 24) & 0xff) : 0;   // v433 ZFL: front-loaded units per CTA
const int u0 = zk_ ? min(U, (int)blockIdx.x * zk_) : (int)((long)U * blockIdx.x / gridDim.x);
const int u1 = zk_ ? min(U, ((int)blockIdx.x + 1) * zk_) : (int)((long)U * (blockIdx.x + 1) / gridDim.x);
const int nu = u1 - u0;
const int pcap = (prew >> 8) & 0x7f;
const int pdec = (prew >> 15) & 1;
const int npre_ = nu < S ? nu : S, nw0_ = npre_ < (prew & 0xff) ? npre_ : (prew & 0xff);
constexpr bool zm = ZM;""")
# 3. z-mode producer: pw staged in shared memory, MU = ZMU
rep("""if constexpr (zm) {
constexpr int MU = 4;
const int c = lane >> 2, q = lane & 3;
float pwv[MU][16];
#pragma unroll
for (int i = 0; i < MU; i++) {
const int kc = (u0 + (i < nu ? i : 0)) % KC;
const float4* wp4 = reinterpret_cast<const float4*>(zpw + kc * 64 + q * 16);
#pragma unroll
for (int jj = 0; jj < 4; jj++) {
const float4 w = __ldg(wp4 + jj);
pwv[i][4 * jj] = w.x; pwv[i][4 * jj + 1] = w.y; pwv[i][4 * jj + 2] = w.z; pwv[i][4 * jj + 3] = w.w;
}
}""",
"""if constexpr (zm) {
constexpr int MU = ZMU;
const int c = lane >> 2, q = lane & 3;
float* pws = reinterpret_cast<float*>(fl + fl_bytes<TN>());   // v433: [MU][64] post weights
if (c == 0) {
#pragma unroll
for (int i = 0; i < MU; i++) {
if (i < nu) {
const int kc = (u0 + i) % KC;
const float4* wp4 = reinterpret_cast<const float4*>(zpw + kc * 64 + q * 16);
float4* dst = reinterpret_cast<float4*>(pws + i * 64 + q * 16);
#pragma unroll
for (int jj = 0; jj < 4; jj++) dst[jj] = __ldg(wp4 + jj);
}
}
}""")
rep("""float v[16];
#pragma unroll
for (int jj = 0; jj < 4; jj++) {
v[4 * jj] = zv[i][jj].x * g * pwv[i][4 * jj]; v[4 * jj + 1] = zv[i][jj].y * g * pwv[i][4 * jj + 1];
v[4 * jj + 2] = zv[i][jj].z * g * pwv[i][4 * jj + 2]; v[4 * jj + 3] = zv[i][jj].w * g * pwv[i][4 * jj + 3];
}""",
"""float v[16];
if (i == 0) __syncwarp();
const float4* pw4 = reinterpret_cast<const float4*>(pws + i * 64 + q * 16);
#pragma unroll
for (int jj = 0; jj < 4; jj++) {
const float4 w = pw4[jj];
v[4 * jj] = zv[i][jj].x * g * w.x; v[4 * jj + 1] = zv[i][jj].y * g * w.y;
v[4 * jj + 2] = zv[i][jj].z * g * w.z; v[4 * jj + 3] = zv[i][jj].w * g * w.w;
}""")
# 4. launcher: ZMU template + smem for pw
rep("""template <int TN, int S, bool ZM = false>
static void wgemm_launch(""", """template <int TN, int S, bool ZM = false, int ZMU = 4>
static void wgemm_launch(""")
rep("""constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024;
auto k = wgemm_kernel<TN, S, ZM>;""", """constexpr int STG = 128 * 128 + ((TN * 128 + 1023) / 1024) * 1024;
size_t sm = (size_t)S * STG + 3 * S * 8 + fl_bytes<TN>() + 1024 + (ZM ? ZMU * 256 : 0);
auto k = wgemm_kernel<TN, S, ZM, ZMU>;""")
# 5. wgemmz host
rep("""TORCH_CHECK((long)(N / 128) * (K / 64) <= 132L * 4, "wgemmz: at most 4 units per CTA");""",
    """const int zk = (int)((prew >> 24) & 0xff);
TORCH_CHECK(zk == 0 ? (long)(N / 128) * (K / 64) <= 132L * 4 : (zk <= 8 && (long)(N / 128) * (K / 64) <= 132L * zk), "wgemmz: units per CTA");""")
rep("""const int pr = (int)(prew & 0xff);
wgemm_launch<8, 6, true>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, zb.numel() >= 4 ? (float4*)zb.data_ptr<float>() : nullptr,""",
    """const int pr = (int)(prew & 0xff) | (zk << 24);
if (zk > 4) wgemm_launch<8, 8, true, 8>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, zb.numel() >= 4 ? (float4*)zb.data_ptr<float>() : nullptr,
zb.numel() >= 4 ? (int)(zb.numel() / 4) : 0, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);
else wgemm_launch<8, 6, true>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, zb.numel() >= 4 ? (float4*)zb.data_ptr<float>() : nullptr,""")
# 6. Python knob + call
rep("""        ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW,""",
    """        ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW | (_UZK << 24),""")
rep('_BND4_ET = int(os.environ.get("MUSE_BND4_ET", "1"))\n',
    '_BND4_ET = int(os.environ.get("MUSE_BND4_ET", "1"))\n_UZK = int(os.environ.get("MUSE_UZK", "0"))   # v433 ZFL: z-mode unpooler units per CTA, front-loaded (0 = even split)\n')
open(out, "w").write(s)
print(out, len(s.encode()))
