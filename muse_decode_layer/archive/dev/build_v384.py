"""v384 = v383 + moe8 FR (grid bit 51, knob _M8FR, default 1): at T = 1 moeprep is not launched; moe8's W_RED warp
computes the token's top-8 (moeprep's key packing + sorting network, bit-identical ids / weights) from the pooler's
logits right after its PDL wait, writes ids / wts (CTA 0), builds the tables (TABB), then converts the pooler output
p -> bf16(p * (1 + pre_expert_norm)) into the x row (XB) and arms XLB; the RMS factor rsqrt(mean(p^2) + 1e-5) scales
the W13 sums before silu (deferred normalization: bf16 rounding is scale-invariant). The producer is gated by TABB only.
The z-mode unpooler (wgemmz) zeroes the p / logits accumulators (moeprep's zero-at-rest duty).
usage: python dev/build_v384.py SRC(v383) OUT"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rep("int prew2;\nint xbulk;\n", "int prew2;\nint xbulk;\nint froute;\n")
rep("constexpr int NBARS = 2 * NSLOT + 3 * NXB + NPK * (NPKB + 1) + 3;", "constexpr int NBARS = 2 * NSLOT + 3 * NXB + NPK * (NPKB + 1) + 4;")
rep("constexpr int TABB = IFR + NXB, BLDB = TABB + 1, XLB = BLDB + 1;", "constexpr int TABB = IFR + NXB, BLDB = TABB + 1, XLB = BLDB + 1, FRB = XLB + 1;")
rep("mbar_init(bars_s + XLB * 8, 1);", "mbar_init(bars_s + XLB * 8, 1); mbar_init(bars_s + FRB * 8, 1);")
rep("p.xbulk = (int)((grid >> 50) & 0x1) && x.size(0) == 1;\n",
    "p.xbulk = (int)((grid >> 50) & 0x1) && x.size(0) == 1;\np.froute = (int)((grid >> 51) & 0x1) && x.size(0) == 1;\n")
rep("""Params p = p_;
p.pp = nullptr; p.lg = nullptr; p.rbias = nullptr; p.gain = nullptr; p.cap = 0;""",
    """Params p = p_;
if (!p_.froute) { p.pp = nullptr; p.lg = nullptr; p.rbias = nullptr; p.gain = nullptr; }
p.cap = 0;""")
rep("const bool pw = p.prew2 && p.T <= MAXT && p.pp == nullptr && p.amax == 0 && p.dynpct == 0;",
    "const bool pw = p.prew2 && p.T <= MAXT && (p.pp == nullptr || p.froute) && p.amax == 0 && p.dynpct == 0;")
rep("""asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
#if defined(M8_FIXED) && defined(M8_PWC)""", """asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
}
__syncthreads();
#if defined(M8_FIXED) && defined(M8_PWC)""")
# --- W_RED: routing after the PDL wait
old_w = """if (warp == W_RED) {
const int g = lane >> 2, c = lane & 3;
const float g1r = __ldg(p.gs1 + lane), g2r = __ldg(p.gs2 + lane);"""
new_w = """if (warp == W_RED) {
const int g = lane >> 2, c = lane & 3;
const float g1r = __ldg(p.gs1 + lane), g2r = __ldg(p.gs2 + lane);
float frbi[8];
if (p.froute) {
#pragma unroll
for (int k = 0; k < 8; k++) frbi[k] = __ldg(p.rbias + k * 32 + lane);
if (lane == 0) {
mbar_expect_tx(bars_s + FRB * 8, HD * 8);
tma_load_ef(smem_u32(smem + PART_OFF), p.gain, HD * 4, bars_s + FRB * 8, l2_evict_normal());
}
}
float rr = 1.f;
int fr_e = -1;"""
rep(old_w, new_w)
old_i = """{
const int npairs = p.T * TOPK;
int v0 = lane < npairs ? (p.rflag ? __ldcg(p.ids + lane) : __ldg(p.ids + lane)) - ls : -1;"""
new_i = """float* frp = reinterpret_cast<float*>(smem + ZST_OFF) + (NCW / 2) * (MAXT * ZST_LD);
if (p.froute) {
if (lane == 0) tma_load_ef(smem_u32(frp), p.pp, HD * 4, bars_s + FRB * 8, l2_evict_normal());
float lg[8], sc[8];
#pragma unroll
for (int k = 0; k < 8; k++) lg[k] = __ldcg(p.lg + k * 32 + lane);
#pragma unroll
for (int k = 0; k < 8; k++) sc[k] = __fdividef(1.f, 1.f + __expf(-lg[k] * 0.1767766952966369f));
uint32_t k0, k1, k2, k3, k4, k5, k6, k7;
k0 = (f2ord(sc[0] + frbi[0]) & 0xFFFFFF00u) | (uint32_t)(255 - (0 * 32 + lane));
k1 = (f2ord(sc[1] + frbi[1]) & 0xFFFFFF00u) | (uint32_t)(255 - (1 * 32 + lane));
k2 = (f2ord(sc[2] + frbi[2]) & 0xFFFFFF00u) | (uint32_t)(255 - (2 * 32 + lane));
k3 = (f2ord(sc[3] + frbi[3]) & 0xFFFFFF00u) | (uint32_t)(255 - (3 * 32 + lane));
k4 = (f2ord(sc[4] + frbi[4]) & 0xFFFFFF00u) | (uint32_t)(255 - (4 * 32 + lane));
k5 = (f2ord(sc[5] + frbi[5]) & 0xFFFFFF00u) | (uint32_t)(255 - (5 * 32 + lane));
k6 = (f2ord(sc[6] + frbi[6]) & 0xFFFFFF00u) | (uint32_t)(255 - (6 * 32 + lane));
k7 = (f2ord(sc[7] + frbi[7]) & 0xFFFFFF00u) | (uint32_t)(255 - (7 * 32 + lane));
MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
MP_CAS(k1, k2) MP_CAS(k5, k6)
MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
MP_CAS(k2, k4) MP_CAS(k3, k5)
MP_CAS(k1, k2) MP_CAS(k3, k4) MP_CAS(k5, k6)
#pragma unroll
for (int s = 1; s < 32; s <<= 1) {
const uint32_t o0 = __shfl_xor_sync(FULL, k7, s), o1 = __shfl_xor_sync(FULL, k6, s);
const uint32_t o2 = __shfl_xor_sync(FULL, k5, s), o3 = __shfl_xor_sync(FULL, k4, s);
const uint32_t o4 = __shfl_xor_sync(FULL, k3, s), o5 = __shfl_xor_sync(FULL, k2, s);
const uint32_t o6 = __shfl_xor_sync(FULL, k1, s), o7 = __shfl_xor_sync(FULL, k0, s);
k0 = max(k0, o0); k1 = max(k1, o1); k2 = max(k2, o2); k3 = max(k3, o3);
k4 = max(k4, o4); k5 = max(k5, o5); k6 = max(k6, o6); k7 = max(k7, o7);
MP_CAS(k0, k4) MP_CAS(k1, k5) MP_CAS(k2, k6) MP_CAS(k3, k7)
MP_CAS(k0, k2) MP_CAS(k1, k3) MP_CAS(k4, k6) MP_CAS(k5, k7)
MP_CAS(k0, k1) MP_CAS(k2, k3) MP_CAS(k4, k5) MP_CAS(k6, k7)
}
uint32_t mine = k0;
mine = lane == 1 ? k1 : mine; mine = lane == 2 ? k2 : mine; mine = lane == 3 ? k3 : mine;
mine = lane == 4 ? k4 : mine; mine = lane == 5 ? k5 : mine; mine = lane == 6 ? k6 : mine;
mine = lane == 7 ? k7 : mine;
const int e = 255 - (int)(mine & 0xFFu), owner = e & 31, slot = e >> 5;
float sv = 0.f;
#pragma unroll
for (int k = 0; k < 8; k++) {
const float xv = __shfl_sync(FULL, sc[k], owner);
sv = slot == k ? xv : sv;
}
float tot = lane < 8 ? sv : 0.f;
tot += __shfl_xor_sync(FULL, tot, 1);
tot += __shfl_xor_sync(FULL, tot, 2);
tot += __shfl_xor_sync(FULL, tot, 4);
if (lane < 8) {
fr_e = e;
if (blockIdx.x == 0) { p.ids_out[lane] = e; p.wts_out[lane] = __fdividef(sv, tot + 1e-15f); }
}
}
{
const int npairs = p.T * TOPK;
int v0 = p.froute ? (fr_e >= 0 ? fr_e - ls : -1) : (lane < npairs ? (p.rflag ? __ldcg(p.ids + lane) : __ldg(p.ids + lane)) - ls : -1);"""
rep(old_i, new_i)
old_t = """__syncwarp();
if (lane == 0) mbar_arrive_rel(bars_s + TABB * 8);"""
new_t = """__syncwarp();
if (lane == 0) mbar_arrive_rel(bars_s + TABB * 8);
if (p.froute) {
float ssq = 0.f;
__nv_bfloat16* xb = reinterpret_cast<__nv_bfloat16*>(smem + XB_OFF);
mbar_wait(bars_s + FRB * 8, 0);
#pragma unroll 8
for (int j = 0; j < 32; j++) {
const float4 v = *reinterpret_cast<const float4*>(frp + 128 * j + 4 * lane);
const float4 gg = *reinterpret_cast<const float4*>(reinterpret_cast<const float*>(smem + PART_OFF) + 128 * j + 4 * lane);
ssq += v.x * v.x + v.y * v.y + v.z * v.z + v.w * v.w;
uint2 h;
h.x = bf2(v.x * gg.x, v.y * gg.y); h.y = bf2(v.z * gg.z, v.w * gg.w);
*reinterpret_cast<uint2*>(xb + 128 * j + 4 * lane) = h;
}
#pragma unroll
for (int o = 16; o > 0; o >>= 1) ssq += __shfl_xor_sync(FULL, ssq, o);
rr = rsqrtf(ssq * (1.f / 4096.f) + 1e-5f);
__syncwarp();
if (lane == 0) mbar_arrive_rel(bars_s + XLB * 8);
}"""
rep(old_t, new_t)
rep("const float gsc = S.gs1[e];", "const float gsc = S.gs1[e] * rr;")
# --- producer: TABB only
rep("""if (p.xbulk) {
mbar_expect_tx(bars_s + XLB * 8, HD * 2);""", """if (p.froute) {
} else if (p.xbulk) {
mbar_expect_tx(bars_s + XLB * 8, HD * 2);""")
# --- consumers: smem x row when xbulk or froute
rep("if (p.xbulk && !dry) {", "if ((p.xbulk || p.froute) && !dry) {")
rep("if (p.xbulk) mbar_wait(bars_s + XLB * 8, 0);", "if (p.xbulk || p.froute) mbar_wait(bars_s + XLB * 8, 0);")
# --- wgemmz: optional zero buffer (p + logits, moeprep's zero-at-rest duty under FR)
rep("""void wgemmz(torch::Tensor wpk, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,
torch::Tensor Y, torch::Tensor ss, int64_t N, int64_t prew) {""",
    """void wgemmz(torch::Tensor wpk, torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor gs2, torch::Tensor pw,
torch::Tensor Y, torch::Tensor ss, int64_t N, int64_t prew, torch::Tensor zb) {""")
rep("wgemm_launch<8, 6, true>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, nullptr, 0, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);",
    "wgemm_launch<8, 6, true>(xm, wp, yo, yo, T, (int)N, K, (int)N, (int)N, zb.numel() >= 4 ? (float4*)zb.data_ptr<float>() : nullptr,\n"
    "zb.numel() >= 4 ? (int)(zb.numel() / 4) : 0, pr, 132, nullptr, 0, 0, 0, 0, zr, zi, zl, zg, zw, zs);")
rep("""            torch::Tensor Y, torch::Tensor ss, int64_t N, int64_t prew);""",
    """            torch::Tensor Y, torch::Tensor ss, int64_t N, int64_t prew, torch::Tensor zb);""")
rep('_ext = load_inline("muse_layer_v297", ', '_ext = load_inline("muse_layer_v384", ')
s = s.replace('"muse_layer_v383_m8"', '"muse_layer_v384_m8"')
# --- layer: knob, skip moeprep at T = 1, pass p / logits, bit 51, zero p + logits in wgemmz
rep("_M8XB = int(os.environ.get(\"MUSE_M8XB\", \"1\"))   # v383: T = 1 x row by the producer's bulk copy\n",
    "_M8XB = int(os.environ.get(\"MUSE_M8XB\", \"1\"))   # v383: T = 1 x row by the producer's bulk copy\n"
    "_M8FR = int(os.environ.get(\"MUSE_M8FR\", \"1\"))   # v384: T = 1 routing + pre-expert norm inside moe8 (no moeprep)\n")
old_mp = """        elif True:
          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,"""
new_mp = """        elif True:
          fr = bool(_M8FR and _MOE8 and T == 1 and T <= _MOE8_MAXT and ucz and not ert)
          if fr:
              plz = st["ws_acc"][T * HIDDEN:T * (HIDDEN + D_EXPERT + N_EXPERTS)]
          else:
           ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,"""
rep(old_mp, new_mp)
# the production moe8 call (with bit 50 from v383): add bit 51 and the fused-routing tensors when fr
old_call_tail = """| (_M8XB << 50)"""
assert s.count(old_call_tail) == 1
s = s.replace(old_call_tail, """| (_M8XB << 50) | ((1 << 51) if fr else 0)""")
old_args = """                        _NOZERO[0], rfl if ert else _NOZERO[0], _NOZERO[0], _NOZERO[0], wts, st["m8am"])"""
assert s.count(old_args) == 1, s.count(old_args)
s = s.replace(old_args, """                        p if fr else _NOZERO[0], (logits if fr else (rfl if ert else _NOZERO[0])), st["router_bias"] if fr else _NOZERO[0],
                        st["g_preexp"] if fr else _NOZERO[0], wts, st["m8am"])""")
rep("""        ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW)""",
    """        ext.wgemmz(st["unpooler_t"], st["m8z"], ids, data["local_start"], st["mgs2"], st["post_w32"], st["ucY"], st["ucss"], nf, _PREW,
                   plz if plz is not None else _NOZERO[0])""")
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s))
