# Layer patch on top of f56stg.py: STG2 (needs STG) for the L = 1 attn_kernel instances (d1 s generic, d16 s FXS):
#  (a) the rx mbarrier init (+ fence.mbarrier_init) and the cluster arrive move BEFORE the PDL wait (no qkv dependence);
#  (b) the gate sigmoids are computed in the finalize from the raw staged bf16 gates (the in-place conversion loop before the
#      tiles is skipped: off the pre-compute critical path).
# Host bit 59 (with bit 57); MUSE_A_STG bit 4 (e.g. 7 = d1 s + d16 s with STG2). Default instances byte-identical.
import sys
src = open(sys.argv[1]).read()


def rep(old, new, count=1):
    global src
    n = src.count(old)
    assert n == count, (n, old[:100])
    src = src.replace(old, new)


rep("int CC = 0, int FX = 0, bool SP1 = false, int FB = 0, bool STG = false>",
    "int CC = 0, int FX = 0, bool SP1 = false, int FB = 0, int STG = 0>")
rep("if constexpr (STG && L == 1) {", "if constexpr (STG != 0 && L == 1) {")
_a = "DEVI uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }\n"
_i = src.index(_a)
src = src[:_i] + _a + "DEVI uint32_t sg2(uint32_t r) { const float2 a = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&r)); const __half2 h = __floats2half2_rn(1.f / (1.f + exp2f(-1.4426950408889634f * a.x)), 1.f / (1.f + exp2f(-1.4426950408889634f * a.y))); return *reinterpret_cast<const uint32_t*>(&h); }\n" + src[_i + len(_a):]

# compact the STG staging block (L = 1: nmine * 8 <= NTHR always, so no fallback loop; shorter bf16 packing)
_b0 = src.index("if constexpr (STG != 0 && L == 1) {\nconst size_t qrow = tok0 * p.qkv_stride, grow")
_b1 = src.index("} else {\nconst size_t qrow = tok0 * p.qkv_stride;\nqkv_stage_sync(smem_u32(qstg + tid * 16)", _b0)
src = src[:_b0] + """if constexpr (STG != 0 && L == 1) {
const size_t qrow = tok0 * p.qkv_stride;
const bool hk = tid < 32, hg = tid < nmine * 8;
const size_t o[3] = {qrow + grp * 16 * 64 + tid * 8, hk ? qrow + p.Hq * 64 + (tid >> 4) * p.Hkv * 64 + grp * HG * 64 + (tid & 15) * 8 : 0, hg ? qrow + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64 + orow(rank + C * (tid >> 3)) * 64 + (tid & 7) * 8 : 0};
uint4 v[3];
if (p.qf) {
float4 x[6];
#pragma unroll
for (int i = 0; i < 6; i++) x[i] = __ldcg(reinterpret_cast<const float4*>(p.qkvf + o[i >> 1]) + (i & 1));
#pragma unroll
for (int i = 0; i < 3; i++) { __nv_bfloat162 h[4] = {__floats2bfloat162_rn(x[2 * i].x, x[2 * i].y), __floats2bfloat162_rn(x[2 * i].z, x[2 * i].w), __floats2bfloat162_rn(x[2 * i + 1].x, x[2 * i + 1].y), __floats2bfloat162_rn(x[2 * i + 1].z, x[2 * i + 1].w)}; v[i] = *reinterpret_cast<uint4*>(h); }
} else {
#pragma unroll
for (int i = 0; i < 3; i++) v[i] = __ldcg(reinterpret_cast<const uint4*>(p.qkv + o[i]));
}
uint8_t* dd[3] = {qstg, kvstg, gs};
#pragma unroll
for (int i = 0; i < 3; i++) if (i == 0 || (i == 1 ? hk : hg)) *reinterpret_cast<uint4*>(dd[i] + tid * 16) = v[i];
""" + src[_b1:]
# (a) pre-wait rx init + arrive
rep('asm volatile("griddepcontrol.wait;" ::: "memory");\nif (p.ltrig == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n',
    'if constexpr (STG == 2 && L == 1) { if (tid == NTHR - 32) { mbar_init(smem_u32(rxbar), 1); mbar_arrive_expect_tx(smem_u32(rxbar), (uint32_t)(nmine * NC * 136)); } cluster_arrive(); }\n'
    'asm volatile("griddepcontrol.wait;" ::: "memory");\nif (p.ltrig == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");\n')
rep("if (tid == NTHR - 32) {\nmbar_init(smem_u32(rxbar), 1);\nmbar_arrive_expect_tx(smem_u32(rxbar), (uint32_t)(nmine * NC * (L == 1 ? 136 : 264)));\n}\ncluster_arrive();\n",
    "if constexpr (!(STG == 2 && L == 1)) {\nif (tid == NTHR - 32) {\nmbar_init(smem_u32(rxbar), 1);\nmbar_arrive_expect_tx(smem_u32(rxbar), (uint32_t)(nmine * NC * (L == 1 ? 136 : 264)));\n}\ncluster_arrive();\n}\n")
# (b) gates: skip the in-place conversion; convert at the finalize reads
gl = ("for (int k = tid; k < nmine * 32; k += NTHR) {\nconst float2 gf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gs)[k]);\n"
      "reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)),\n"
      "rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y)));\n}\n")
rep(gl, "if constexpr (!(STG == 2 && L == 1)) {\n" + gl + "}\n")
# gate reader: raw bf16x4 -> sigmoid f16x4 when STG2 (L == 1 finalize reads)
helper = "auto gload = [&](const uint8_t* q) { uint2 r = *reinterpret_cast<const uint2*>(q); if constexpr (STG == 2 && L == 1) { r.x = sg2(r.x); r.y = sg2(r.y); } return r; };\n"
pn = "auto patch_new = [&]() {\n"
assert src.count(pn) == 1
src = src.replace(pn, helper + pn)
rep("gv = *reinterpret_cast<const uint2*>(gs + rr * 128 + d4 * 8);\n", "gv = gload(gs + rr * 128 + d4 * 8);\n")
rep("const uint2 gv = fin ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);\nfinalize_row_s(p, a, vs, gv, tok0 + j, qh, d4, fin);",
    "const uint2 gv = fin ? gload(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);\nfinalize_row_s(p, a, vs, gv, tok0 + j, qh, d4, fin);")
rep("const uint2 gv = act ? *reinterpret_cast<const uint2*>(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);\nfinalize_row_s(p, a, vs, gv, tok0 + j, qh, d4, act);",
    "const uint2 gv = act ? gload(gs + ri * 128 + d4 * 8) : make_uint2(0, 0);\nfinalize_row_s(p, a, vs, gv, tok0 + j, qh, d4, act);")
# host: bit 59 selects the STG2 twins of the two STG instances
rep("attn_kernel<1, STAGES, true, false, false, false, false, 0, 0, false, 0, true>",
    "(((pt_prefetch >> 59) & 1) ? attn_kernel<1, STAGES, true, false, false, false, false, 0, 0, false, 0, 2> : attn_kernel<1, STAGES, true, false, false, false, false, 0, 0, false, 0, 1>)")
rep("attn_kernel<1, 3, true, false, false, false, false, 8, 1, true, 2, true>",
    "(((pt_prefetch >> 59) & 1) ? attn_kernel<1, 3, true, false, false, false, false, 8, 1, true, 2, 2> : attn_kernel<1, 3, true, false, false, false, false, 8, 1, true, 2, 1>)")
rep("| ((1 << 57) if (L == 1 and window and (((_A_STG & 1) and B == 1 and not oneh) or ((_A_STG & 2) and fxs))) else 0)",
    "| (((1 << 57) | ((1 << 59) if (_A_STG & 4) else 0)) if (L == 1 and window and (((_A_STG & 1) and B == 1 and not oneh) or ((_A_STG & 2) and fxs))) else 0)")
rep('_ATTN_NAME = "muse_layer_v375_attn_fxs3_stg"', '_ATTN_NAME = "muse_layer_v375_attn_fxs3_stg2"')
open(sys.argv[2], "w").write(src)
print("wrote", sys.argv[2], len(src))
