# sub_v594.py = sub_v592.py + KVF (lean1s / lean8s VAR bit 16384): the K/V gathers are issued right after the page-table entries,
# BEFORE the RoPE sincosf (which needs the cold inv_freq load), and the RoPE runs in the gathers' latency. Default instances unchanged.
import sys
src = open(sys.argv[1]).read()
def rep(old, new, count=1):
    global src
    n = src.count(old); assert n == count, (n, old[:90]); src = src.replace(old, new)
# lean8s
old8 = """  {   // RoPE table for positions P..P+7 (fills the entries' latency)
    float sn, cn;
    sincosf((float)(P + (tid >> 5)) * fr, &sn, &cn);
    if (tid < 256) sct[tid] = make_float2(cn, sn);
  }
  uint4 kr[2], vr[2];
  #pragma unroll
  for (int i = 0; i < NI; i++) {
    if (ent[i] >= 0) {
      kr[i] = lv_ldg128(p.k_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
      vr[i] = lv_ldg128(p.v_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
    } else {
      kr[i] = make_uint4(0, 0, 0, 0); vr[i] = make_uint4(0, 0, 0, 0);
    }
  }
"""
new8 = """  if constexpr (!(VAR & 16384)) {   // RoPE table for positions P..P+7 (fills the entries' latency)
    float sn, cn;
    sincosf((float)(P + (tid >> 5)) * fr, &sn, &cn);
    if (tid < 256) sct[tid] = make_float2(cn, sn);
  }
  uint4 kr[2], vr[2];
  #pragma unroll
  for (int i = 0; i < NI; i++) {
    if (ent[i] >= 0) {
      kr[i] = lv_ldg128(p.k_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
      vr[i] = lv_ldg128(p.v_cache + ((size_t)ent[i] * p.Hkv + kh) * 64 + 16 * gc);
    } else {
      kr[i] = make_uint4(0, 0, 0, 0); vr[i] = make_uint4(0, 0, 0, 0);
    }
  }
  if constexpr ((VAR & 16384) != 0) {   // KVF: the RoPE table after the K/V gathers' issue (fills their latency)
    float sn, cn;
    sincosf((float)(P + (tid >> 5)) * fr, &sn, &cn);
    if (tid < 256) sct[tid] = make_float2(cn, sn);
  }
"""
rep(old8, new8)
# lean1s
rep("""  float sn, cn;   // RoPE at position P, frequency lane (fills the entries' latency)
  sincosf((float)P * fr, &sn, &cn);
  uint4 kr[2], vr[2];
  const uint32_t kvs = smem_u32(KVS) + tid * 64;
""", """  float sn, cn;   // RoPE at position P, frequency lane (fills the entries' latency)
  if constexpr (!(VAR & 16384)) sincosf((float)P * fr, &sn, &cn);
  uint4 kr[2], vr[2];
  const uint32_t kvs = smem_u32(KVS) + tid * 64;
""")
rep("""      kr[i] = make_uint4(0, 0, 0, 0); vr[i] = make_uint4(0, 0, 0, 0);
    }
  }
  if (VAR & 8) cp_commit();
  if (tid == 0 && owner) {""", """      kr[i] = make_uint4(0, 0, 0, 0); vr[i] = make_uint4(0, 0, 0, 0);
    }
  }
  if constexpr ((VAR & 16384) != 0) sincosf((float)P * fr, &sn, &cn);   // KVF: RoPE in the gathers' latency
  if (VAR & 8) cp_commit();
  if (tid == 0 && owner) {""")
# instances
rep("  auto kern = var == 2115 ? lean8s_kernel<2115> :", "  auto kern = var == 16451 ? lean8s_kernel<16451> : var == 16387 ? lean8s_kernel<16387> : var == 2115 ? lean8s_kernel<2115> :")
rep("  auto kern = var == 8195 ? lean1s_kernel<8195> :", "  auto kern = var == 16387 ? lean1s_kernel<16387> : var == 24579 ? lean1s_kernel<24579> : var == 8195 ? lean1s_kernel<8195> :")
rep('"muse_attn_v592"', '"muse_attn_v594"')
open(sys.argv[2], "w").write(src); print("wrote", sys.argv[2])
