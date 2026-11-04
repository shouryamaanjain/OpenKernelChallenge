# Layer patch (for the muse-decode-layer session), on sub_final56.py: STG = batched post-wait row staging in attn_kernel (L = 1).
# Stamps (scratch/layerph/f56ph.py, local H100, d1 s): the post-wait staging of the token's q / new k,v / gate rows took 0.72 us
# for L2 hits because qkv_stage_sync() stores each load before the next is issued (thread 0: q, k/v, gate = 3 serialized L2
# round trips). STG issues all of a thread's loads first, then the shared stores (one round trip).
#   MUSE_A_STG bit 1: decode-1 sliding generic instance (attn_kernel<1, STAGES, true>, B = 1, window) -> STG twin.
#   MUSE_A_STG bit 2: the FXS decode-16 sliding instance (C 8, FB 2) -> STG twin.
# Host bit 57; template flag STG (default false: existing instances byte-identical); attention module renamed (_stg).
# usage: python3 mk_stg.py /home/ubuntu/okc-work/muse_decode_layer/sub_final56.py out.py
import sys
src = open(sys.argv[1]).read()


def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (n, old[:100])
    src = src.replace(old, new)


rep("template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool SP1 = false, int FB = 0>",
    "template <int L, int STAGES, bool TCM, bool ONEH = false, bool HS = false, bool D1S = false, bool D1F = false, int CC = 0, int FX = 0, bool SP1 = false, int FB = 0, bool STG = false>")

old_stage = """{
const size_t qrow = tok0 * p.qkv_stride;
qkv_stage_sync(smem_u32(qstg + tid * 16), p, qrow + grp * 16 * 64 + tid * 8);
if (tid < 32) qkv_stage_sync(smem_u32(kvstg + tid * 16), p, qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8);
const size_t grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
for (int k = tid; k < nmine * 8; k += NTHR)
qkv_stage_sync(smem_u32(gs + k * 16), p, grow + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);
}"""
new_stage = """if constexpr (STG && L == 1) {
const size_t qrow = tok0 * p.qkv_stride, grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
const bool hk = tid < 32, hg = tid < nmine * 8;
const size_t o[3] = {qrow + grp * 16 * 64 + tid * 8, hk ? qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8 : 0, hg ? grow + orow(rank + C * (tid >> 3)) * 64 + (tid & 7) * 8 : 0};
uint4 v[3];
if (p.qf) {
float4 x[6];
#pragma unroll
for (int i = 0; i < 3; i++) { x[2 * i] = __ldcg(reinterpret_cast<const float4*>(p.qkvf + o[i])); x[2 * i + 1] = __ldcg(reinterpret_cast<const float4*>(p.qkvf + o[i]) + 1); }
#pragma unroll
for (int i = 0; i < 3; i++) { __nv_bfloat162 h[4] = {__floats2bfloat162_rn(x[2 * i].x, x[2 * i].y), __floats2bfloat162_rn(x[2 * i].z, x[2 * i].w), __floats2bfloat162_rn(x[2 * i + 1].x, x[2 * i + 1].y), __floats2bfloat162_rn(x[2 * i + 1].z, x[2 * i + 1].w)}; v[i] = *reinterpret_cast<uint4*>(h); }
} else {
#pragma unroll
for (int i = 0; i < 3; i++) v[i] = __ldcg(reinterpret_cast<const uint4*>(p.qkv + o[i]));
}
uint8_t* dd[3] = {qstg, kvstg, gs};
#pragma unroll
for (int i = 0; i < 3; i++) if (i == 0 || (i == 1 ? hk : hg)) asm volatile("st.shared.v4.b32 [%0], {%1, %2, %3, %4};\\n" :: "r"(smem_u32(dd[i] + tid * 16)), "r"(v[i].x), "r"(v[i].y), "r"(v[i].z), "r"(v[i].w) : "memory");
for (int k = tid + NTHR; k < nmine * 8; k += NTHR)
qkv_stage_sync(smem_u32(gs + k * 16), p, grow + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);
} else {
const size_t qrow = tok0 * p.qkv_stride;
qkv_stage_sync(smem_u32(qstg + tid * 16), p, qrow + grp * 16 * 64 + tid * 8);
if (tid < 32) qkv_stage_sync(smem_u32(kvstg + tid * 16), p, qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8);
const size_t grow = qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;
for (int k = tid; k < nmine * 8; k += NTHR)
qkv_stage_sync(smem_u32(gs + k * 16), p, grow + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);
}"""
rep(old_stage, new_stage)

rep("auto kern = l1st == 3 ? (tcm ? attn_kernel<1, 3, true> : attn_kernel<1, 3, false>) : (tcm ? attn_kernel<1, STAGES, true> : attn_kernel<1, STAGES, false>);",
    "auto kern = l1st == 3 ? (tcm ? attn_kernel<1, 3, true> : attn_kernel<1, 3, false>) : (tcm ? (((pt_prefetch >> 57) & 1) ? attn_kernel<1, STAGES, true, false, false, false, false, 0, 0, false, 0, true> : attn_kernel<1, STAGES, true>) : attn_kernel<1, STAGES, false>);")
rep("kern = C == 8 ? (((pt_prefetch >> 47) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 8, 1, true, 2> : attn_kernel<1, 3, true, false, false, false, false, 8, 1, true>)",
    "kern = C == 8 ? (((pt_prefetch >> 47) & 1) ? (((pt_prefetch >> 57) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 8, 1, true, 2, true> : attn_kernel<1, 3, true, false, false, false, false, 8, 1, true, 2>) : attn_kernel<1, 3, true, false, false, false, false, 8, 1, true>)")

rep('_A_FXS = int(os.environ.get("MUSE_A_FXS", "4"))',
    '_A_FXS = int(os.environ.get("MUSE_A_FXS", "4"))\n_A_STG = int(os.environ.get("MUSE_A_STG", "0"))')
rep("                         | (4194304 if oneh else 0) | lce, cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])",
    "                         | ((1 << 57) if (L == 1 and window and (((_A_STG & 1) and B == 1 and not oneh) or ((_A_STG & 2) and fxs))) else 0)\n"
    "                         | (4194304 if oneh else 0) | lce, cfg[\"sm_scale\"] * cfg[\"qk_scale_factor\"])")
rep('_ATTN_NAME = "muse_layer_v375_attn_fxs3"', '_ATTN_NAME = "muse_layer_v375_attn_fxs3_stg"')
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2], len(src), "bytes")
