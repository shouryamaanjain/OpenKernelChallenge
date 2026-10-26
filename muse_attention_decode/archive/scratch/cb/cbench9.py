# Standalone attn8v consumer benchmark: 2 consumer warpgroups per CTA (132 CTAs), static K / V^T tiles in smem,
# the attn8v softmax + wgmma loop. Prints clk per tile for each MODE (bit flags, see MODES below).
import torch, sys, re
from torch.utils.cpp_extension import load_inline
src_all = open("/work/muse_attention_decode/sub_v140.py").read()
cuda = src_all[src_all.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""'):]
helpers = cuda[:cuda.index("template <int L, int STAGES, bool TCM>")]
helpers = helpers.replace("DEVI void named_bar(int id, int n)", 'DEVI void wg_wait1() { asm volatile("wgmma.wait_group.sync.aligned 1;\\n" ::: "memory"); }\nDEVI void named_bar(int id, int n)', 1) if "wg_wait1" not in helpers else helpers
NK, NV = 8, 4
kern = r'''

DEVI void wgmma_ss_n72(float (&d)[36], uint64_t da, uint64_t db) {
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n72k32.f32.e4m3.e4m3 "
    "{%%0,%%1,%%2,%%3,%%4,%%5,%%6,%%7,%%8,%%9,%%10,%%11,%%12,%%13,%%14,%%15,%%16,%%17,%%18,%%19,%%20,%%21,%%22,%%23,%%24,%%25,%%26,%%27,%%28,%%29,%%30,%%31,%%32,%%33,%%34,%%35},"
    "%%36, %%37, 1, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31]),
      "+f"(d[32]),"+f"(d[33]),"+f"(d[34]),"+f"(d[35])
    : "l"(da), "l"(db));
}
DEVI void wgmma_n64x(float (&d)[36], const uint32_t (&a)[4], uint64_t desc) {   // RS n64 into the first 32 of 36
  asm volatile(
    "{\n"
    "wgmma.mma_async.sync.aligned.m64n64k32.f32.e4m3.e4m3 "
    "{%%0,%%1,%%2,%%3,%%4,%%5,%%6,%%7,%%8,%%9,%%10,%%11,%%12,%%13,%%14,%%15,%%16,%%17,%%18,%%19,%%20,%%21,%%22,%%23,%%24,%%25,%%26,%%27,%%28,%%29,%%30,%%31},"
    "{%%32,%%33,%%34,%%35}, %%36, 1, 1, 1;\n}\n"
    : "+f"(d[0]),"+f"(d[1]),"+f"(d[2]),"+f"(d[3]),"+f"(d[4]),"+f"(d[5]),"+f"(d[6]),"+f"(d[7]),
      "+f"(d[8]),"+f"(d[9]),"+f"(d[10]),"+f"(d[11]),"+f"(d[12]),"+f"(d[13]),"+f"(d[14]),"+f"(d[15]),
      "+f"(d[16]),"+f"(d[17]),"+f"(d[18]),"+f"(d[19]),"+f"(d[20]),"+f"(d[21]),"+f"(d[22]),"+f"(d[23]),
      "+f"(d[24]),"+f"(d[25]),"+f"(d[26]),"+f"(d[27]),"+f"(d[28]),"+f"(d[29]),"+f"(d[30]),"+f"(d[31])
    : "r"(a[0]),"r"(a[1]),"r"(a[2]),"r"(a[3]), "l"(desc));
}
constexpr int CB_NK = %d, CB_NV = %d;
constexpr int KTB = 64 * 64, VTB = 72 * 64;
template <int MODE>
__global__ void __launch_bounds__(256, 1) cbench(int ntiles, float* outp, int64_t* clk) {
  constexpr bool PVN64 = MODE & 256, PVSS = MODE & 512, PV1H = MODE & 1024, PSTORE = MODE & 2048, RSCONST = MODE & 4096, NOFENCE = MODE & 8192, NOBAR = MODE & 16384;
  constexpr bool V139 = MODE & 1, PP = MODE & 2, NOMUFU = MODE & 4, NOMAX = MODE & 8, ONEWG = MODE & 16, NOPV = MODE & 32, NOQK = MODE & 64, STALE = MODE & 128;
  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* Q8 = smem;
  uint8_t* kring = smem + 2 * KTB;
  uint8_t* vt = kring + CB_NK * 2 * KTB;
  uint8_t* pbuf = vt + CB_NV * 2 * VTB;   // [2 WG][2 heads][64][64] e4m3 P, 64B-swizzled (A operand of P.V)
  const int tid = threadIdx.x, wg = tid >> 7, wtid = tid & 127, warp = wtid >> 5, lane = tid & 31, g = lane >> 2, t = lane & 3;
  // fill: e4m3 values in [-1, 1) (small exponents), V^T ones rows
  for (int i = tid; i < (2 * KTB + CB_NK * 2 * KTB + CB_NV * 2 * VTB) / 4; i += 256) {
    uint32_t h = (uint32_t)i * 2654435761u ^ (blockIdx.x * 40503u);
    h ^= h >> 13; h *= 0x5bd1e995u; h ^= h >> 15;
    reinterpret_cast<uint32_t*>(smem)[i] = h & 0xB7B7B7B7u;   // sign + exponent <= 6 (|x| < 1) + mantissa
  }
  __syncthreads();
  for (int k = tid; k < CB_NV * 2 * 32; k += 256)
    reinterpret_cast<uint4*>(vt + (k >> 5) * VTB + 64 * 64)[k & 31] = make_uint4(0x38383838u, 0x38383838u, 0x38383838u, 0x38383838u);
  fence_async_smem();
  __syncthreads();
  const uint32_t kring_u = smem_u32(kring), vt_u = smem_u32(vt);
  const int cw = __shfl_sync(0xffffffffu, wg, 0);
  if (ONEWG && cw == 1) return;
  const int step = ONEWG ? 1 : 2;
  const float cs = 0.125f * 5.47f * 1.4426950408889634f;
  long long c0 = clock64();
  uint32_t sink = 0;
  const uint64_t dqa = desc_sw64(smem_u32(Q8)), dqb = desc_sw64(smem_u32(Q8 + KTB));
  float oa[36], ob[36];
  #pragma unroll
  for (int i = 0; i < 36; i++) { oa[i] = 0.f; ob[i] = 0.f; }
  float m[4] = {-INFINITY, -INFINITY, -INFINITY, -INFINITY};
  float sa[32], sb[32];
  uint32_t pa[2][4], pb[2][4];
  #pragma unroll
  for (int i = 0; i < 2; i++) for (int j = 0; j < 4; j++) { pa[i][j] = 0; pb[i][j] = 0; }
  auto issue_qk = [&](int it) {
    const uint32_t ka = kring_u + (it %% CB_NK) * 2 * KTB;
    const uint64_t dka = desc_sw64(ka), dkb = desc_sw64(ka + KTB);
    fence_f(sa); fence_f(sb);
    wg_fence();
    if (!NOQK) {
      wgmma_ss_n64(sa, dqa, dka, 0);
      wgmma_ss_n64(sa, dqa + 2, dka + 2, 1);
      wgmma_ss_n64(sb, dqb, dkb, 0);
      wgmma_ss_n64(sb, dqb + 2, dkb + 2, 1);
    }
  };
  auto issue_pv = [&](int it) {
    fence_u4(pa[0]); fence_u4(pa[1]); fence_u4(pb[0]); fence_u4(pb[1]);
    fence_f(oa); fence_f(ob);
    wg_fence();
    const uint32_t va = vt_u + (it %% CB_NV) * 2 * VTB;
    const uint64_t dva = desc_sw64(va), dvb = desc_sw64(va + VTB);
    if (!NOPV) {
      if (PSTORE) {
        const uint64_t dpa = desc_sw64(smem_u32(pbuf + cw * 2 * KTB)), dpb = desc_sw64(smem_u32(pbuf + cw * 2 * KTB + KTB));
        wgmma_ss_n72(oa, dpa, dva);
        wgmma_ss_n72(oa, dpa + 2, dva + 2);
        wgmma_ss_n72(ob, dpb, dvb);
        wgmma_ss_n72(ob, dpb + 2, dvb + 2);
      } else if (PVSS) {
        wgmma_ss_n72(oa, dqa, dva);
        wgmma_ss_n72(oa, dqa + 2, dva + 2);
        if (!PV1H) { wgmma_ss_n72(ob, dqb, dvb); wgmma_ss_n72(ob, dqb + 2, dvb + 2); }
      } else if (PVN64) {
        wgmma_n64x(oa, pa[0], dva);
        wgmma_n64x(oa, pa[1], dva + 2);
        if (!PV1H) { wgmma_n64x(ob, pb[0], dvb); wgmma_n64x(ob, pb[1], dvb + 2); }
      } else if (RSCONST) {
        const uint32_t c4[4] = {0x38383838u, 0x30303030u, 0x38383838u, 0x30303030u};
        wgmma_n72(oa, c4, dva);
        wgmma_n72(oa, c4, dva + 2);
        wgmma_n72(ob, c4, dvb); wgmma_n72(ob, c4, dvb + 2);
      } else {
        wgmma_n72(oa, pa[0], dva);
        wgmma_n72(oa, pa[1], dva + 2);
        if (!PV1H) { wgmma_n72(ob, pb[0], dvb); wgmma_n72(ob, pb[1], dvb + 2); }
      }
    }
  };
  if (MODE & 32768) {
    constexpr bool HPS = MODE & 65536, HKEEP = MODE & 131072, NORESC = MODE & 262144, NOFSX = MODE & 524288, NOINPL = MODE & 1048576;   // P via smem (SS) / keep P registers alive until retired
    const uint32_t pbw = smem_u32(pbuf + cw * 2 * KTB);
    // head-interleaved: softmax of head 0 overlaps head 1's wgmmas and vice versa (no extra S registers)
    auto qk_h = [&](int it, int h) {
      const uint32_t ka = kring_u + (it %% CB_NK) * 2 * KTB + h * KTB;
      const uint64_t dk = desc_sw64(ka), dq = h ? dqb : dqa;
      float (&sx)[32] = h ? sb : sa;
      if (!NOFSX) fence_f(sx);
      wg_fence();
      wgmma_ss_n64(sx, dq, dk, 0);
      wgmma_ss_n64(sx, dq + 2, dk + 2, 1);
    };
    auto pv_h = [&](int it, int h) {
      uint32_t (&px)[2][4] = h ? pb : pa;
      float (&ox)[36] = h ? ob : oa;
      fence_f(ox);
      const uint64_t dv = desc_sw64(vt_u + (it %% CB_NV) * 2 * VTB + h * VTB);
      if (HPS) {
        const uint64_t dp = desc_sw64(pbw + h * KTB);
        wg_fence();
        wgmma_ss_n72(ox, dp, dv);
        wgmma_ss_n72(ox, dp + 2, dv + 2);
      } else {
        fence_u4(px[0]); fence_u4(px[1]);
        wg_fence();
        wgmma_n72(ox, px[0], dv);
        wgmma_n72(ox, px[1], dv + 2);
      }
    };
    auto softmax_h = [&](int h) {
      float (&sx)[32] = h ? sb : sa;
      float (&ox)[36] = h ? ob : oa;
      uint32_t (&px)[2][4] = h ? pb : pa;
      if (!NOFSX) fence_f(sx);
      float mx[2];
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float a0 = fmaxf(sx[2 * hf], sx[2 * hf + 1]), a1 = fmaxf(sx[4 + 2 * hf], sx[4 + 2 * hf + 1]);
        #pragma unroll
        for (int i = 2; i < 8; i += 2) {
          a0 = fmaxf(a0, fmaxf(sx[4 * i + 2 * hf], sx[4 * i + 2 * hf + 1]));
          a1 = fmaxf(a1, fmaxf(sx[4 * i + 4 + 2 * hf], sx[4 * i + 4 + 2 * hf + 1]));
        }
        mx[hf] = fmaxf(a0, a1);
      }
      #pragma unroll
      for (int k = 0; k < 2; k++) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 1));
      #pragma unroll
      for (int k = 0; k < 2; k++) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 2));
      float al[2], nmx[2];
      #pragma unroll
      for (int k = 0; k < 2; k++) {
        const float mn = fmaxf(m[2 * h + k], mx[k] * cs);
        al[k] = (mn == m[2 * h + k]) ? 1.f : ex2(m[2 * h + k] - mn);
        m[2 * h + k] = mn;
        nmx[k] = (mn == -INFINITY) ? 0.f : OFFSET - mn;
      }
      float e[32];
      #pragma unroll
      for (int i = 0; i < 32; i++) e[i] = ex2(fmaf(sx[i], cs, (i & 2) ? nmx[1] : nmx[0]));
      if (!NORESC && __any_sync(0xffffffffu, al[0] != 1.f || al[1] != 1.f)) {
        fence_f(ox);
        #pragma unroll
        for (int i = 0; i < 9; i++) { ox[4 * i] *= al[0]; ox[4 * i + 1] *= al[0]; ox[4 * i + 2] *= al[1]; ox[4 * i + 3] *= al[1]; }
      }
      fence_u4(px[0]); fence_u4(px[1]);
      #pragma unroll
      for (int kk = 0; kk < 2; kk++) {
        const float* d = e + 16 * kk;
        px[kk][0] = pack4_e4m3(d[0], d[1], d[4], d[5]);
        px[kk][1] = pack4_e4m3(d[2], d[3], d[6], d[7]);
        px[kk][2] = pack4_e4m3(d[8], d[9], d[12], d[13]);
        px[kk][3] = pack4_e4m3(d[10], d[11], d[14], d[15]);
        if (!HPS) {
          #pragma unroll
          for (int q = 0; q < 4; q++) sink += px[kk][q];
        }
      }
      if (NOINPL) {   // keep S alive past the exps: they cannot overwrite the accumulator registers
        #pragma unroll
        for (int i = 0; i < 32; i++) sink ^= __float_as_uint(sx[i]);
      }
      if (HPS) {   // P -> smem (A operand of the SS P.V), fenced for the async proxy, whole warpgroup
        const int j = lane >> 3, r = 16 * warp + (lane & 7) + 8 * (j & 1);
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
          const int ch = 2 * kk + (j >> 1);
          const uint32_t a = pbw + h * KTB + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4);
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%%0], {%%1,%%2,%%3,%%4};\n" :: "r"(a), "r"(px[kk][0]), "r"(px[kk][1]), "r"(px[kk][2]), "r"(px[kk][3]) : "memory");
        }
        fence_async_smem();
        named_bar(10 + cw, 128);
      }
    };
    // prologue: QK of both heads for the first tile, as two groups
    qk_h(cw, 0); wg_commit();
    qk_h(cw, 1); wg_commit();
    wg_wait1();                     // head 0's S ready
    #pragma unroll 1
    for (int it = cw; it < ntiles; it += step) {
      softmax_h(0);
      pv_h(it, 0); qk_h(it + step, 0); wg_commit();   // G1(it)
      wg_wait1();                   // G2(it - step) done: head 1's S(it) ready, its P.V(it - step) done
      if (HKEEP) { sink ^= pb[0][0] ^ pb[0][1] ^ pb[0][2] ^ pb[0][3] ^ pb[1][0] ^ pb[1][1] ^ pb[1][2] ^ pb[1][3]; }
      softmax_h(1);
      pv_h(it, 1); qk_h(it + step, 1); wg_commit();   // G2(it)
      wg_wait1();                   // G1(it) done: head 0's S(it + step) ready, its P.V(it) done
      if (HKEEP) { sink ^= pa[0][0] ^ pa[0][1] ^ pa[0][2] ^ pa[0][3] ^ pa[1][0] ^ pa[1][1] ^ pa[1][2] ^ pa[1][3]; }
    }
    wg_wait0();
    fence_f(oa); fence_f(ob);
  } else {
  if (NOQK) {   // one real QK so S holds values
    wg_fence();
    wgmma_ss_n64(sa, dqa, desc_sw64(kring_u), 0); wgmma_ss_n64(sb, dqb, desc_sw64(kring_u + KTB), 0);
  }
  issue_qk(cw);
  wg_commit();
  if (!V139) wg_wait0();
  if (PP && cw == 1) named_arrive(8, 256);
  #pragma unroll 1
  for (int it = cw; it < ntiles; it += step) {
    if (V139) { if (it == cw) wg_wait0(); else wg_wait1(); }
    if (PP) named_bar(8 + cw, 256);
    fence_f(sa); fence_f(sb);
    float mx[4];
    if (NOMAX) {
      mx[0] = mx[1] = mx[2] = mx[3] = 2.0f;
    } else {
      #pragma unroll
      for (int hf = 0; hf < 2; hf++) {
        float a0 = fmaxf(sa[2 * hf], sa[2 * hf + 1]), a1 = fmaxf(sa[4 + 2 * hf], sa[4 + 2 * hf + 1]);
        float b0 = fmaxf(sb[2 * hf], sb[2 * hf + 1]), b1 = fmaxf(sb[4 + 2 * hf], sb[4 + 2 * hf + 1]);
        #pragma unroll
        for (int i = 2; i < 8; i += 2) {
          a0 = fmaxf(a0, fmaxf(sa[4 * i + 2 * hf], sa[4 * i + 2 * hf + 1]));
          a1 = fmaxf(a1, fmaxf(sa[4 * i + 4 + 2 * hf], sa[4 * i + 4 + 2 * hf + 1]));
          b0 = fmaxf(b0, fmaxf(sb[4 * i + 2 * hf], sb[4 * i + 2 * hf + 1]));
          b1 = fmaxf(b1, fmaxf(sb[4 * i + 4 + 2 * hf], sb[4 * i + 4 + 2 * hf + 1]));
        }
        mx[hf] = fmaxf(a0, a1);
        mx[2 + hf] = fmaxf(b0, b1);
      }
      #pragma unroll
      for (int k = 0; k < 4; k++) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 1));
      #pragma unroll
      for (int k = 0; k < 4; k++) mx[k] = fmaxf(mx[k], __shfl_xor_sync(0xffffffffu, mx[k], 2));
    }
    float alpha[4], nm[4];
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      const float mn = fmaxf(m[k], mx[k] * cs);
      alpha[k] = (mn == m[k]) ? 1.f : ex2(m[k] - mn);
      m[k] = mn;
      nm[k] = (mn == -INFINITY) ? 0.f : OFFSET - mn;
    }
    float ea[32], eb[32];
    #pragma unroll
    for (int i = 0; i < 32; i++) {
      if (NOMUFU) {
        ea[i] = fmaf(sa[i], cs, (i & 2) ? nm[1] : nm[0]);
        eb[i] = fmaf(sb[i], cs, (i & 2) ? nm[3] : nm[2]);
      } else {
        ea[i] = ex2(fmaf(sa[i], cs, (i & 2) ? nm[1] : nm[0]));
        eb[i] = ex2(fmaf(sb[i], cs, (i & 2) ? nm[3] : nm[2]));
      }
    }
    if (PP && it + 1 < ntiles) named_arrive(8 + (cw ^ 1), 256);
    if (V139) {
      wg_wait0();
      fence_f(oa); fence_f(ob);
      fence_u4(pa[0]); fence_u4(pa[1]); fence_u4(pb[0]); fence_u4(pb[1]);
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++) {
      const float* d = ea + 16 * kk;
      pa[kk][0] = pack4_e4m3(d[0], d[1], d[4], d[5]);
      pa[kk][1] = pack4_e4m3(d[2], d[3], d[6], d[7]);
      pa[kk][2] = pack4_e4m3(d[8], d[9], d[12], d[13]);
      pa[kk][3] = pack4_e4m3(d[10], d[11], d[14], d[15]);
      const float* f = eb + 16 * kk;
      pb[kk][0] = pack4_e4m3(f[0], f[1], f[4], f[5]);
      pb[kk][1] = pack4_e4m3(f[2], f[3], f[6], f[7]);
      pb[kk][2] = pack4_e4m3(f[8], f[9], f[12], f[13]);
      pb[kk][3] = pack4_e4m3(f[10], f[11], f[14], f[15]);
    }
    #pragma unroll
    for (int kk = 0; kk < 2; kk++)
      #pragma unroll
      for (int e = 0; e < 4; e++) sink += pa[kk][e] ^ pb[kk][e];
    if (PSTORE) {
      const uint32_t pb0 = smem_u32(pbuf + cw * 2 * KTB);
      const int j = lane >> 3, r = 16 * warp + (lane & 7) + 8 * (j & 1);
      #pragma unroll
      for (int hh = 0; hh < 2; hh++)
        #pragma unroll
        for (int kk = 0; kk < 2; kk++) {
          const int ch = 2 * kk + (j >> 1);
          const uint32_t a = pb0 + hh * KTB + r * 64 + ((ch ^ ((r >> 1) & 3)) << 4);
          const uint32_t* q = hh ? pb[kk] : pa[kk];
          asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%%0], {%%1,%%2,%%3,%%4};\n" :: "r"(a), "r"(q[0]), "r"(q[1]), "r"(q[2]), "r"(q[3]) : "memory");
        }
      if (!NOFENCE) fence_async_smem();
      if (!NOBAR) named_bar(10 + cw, 128);
    }
    if (__any_sync(0xffffffffu, alpha[0] != 1.f || alpha[1] != 1.f || alpha[2] != 1.f || alpha[3] != 1.f)) {
      #pragma unroll
      for (int i = 0; i < 9; i++) {
        oa[4 * i] *= alpha[0]; oa[4 * i + 1] *= alpha[0]; oa[4 * i + 2] *= alpha[1]; oa[4 * i + 3] *= alpha[1];
        ob[4 * i] *= alpha[2]; ob[4 * i + 1] *= alpha[2]; ob[4 * i + 2] *= alpha[3]; ob[4 * i + 3] *= alpha[3];
      }
    }
    if (V139) {
      issue_qk(it + step);
      wg_commit();
      issue_pv(it);
      wg_commit();
    } else {
      issue_pv(it);
      issue_qk(it + step);
      wg_commit();
      wg_wait0();
      fence_f(oa); fence_f(ob); fence_f(sa); fence_f(sb);
      fence_u4(pa[0]); fence_u4(pa[1]); fence_u4(pb[0]); fence_u4(pb[1]);
    }
  }
  wg_wait0();
  fence_f(oa); fence_f(ob);
  }
  long long c1 = clock64();
  float acc = 0.f;
  #pragma unroll
  for (int i = 0; i < 36; i++) acc += oa[i] + ob[i];
  outp[blockIdx.x * 256 + tid] = acc + (float)(sink & 0xff);
  if (wtid == 0) clk[blockIdx.x * 2 + cw] = c1 - c0;
}
void run(torch::Tensor out, torch::Tensor clk, int64_t mode, int64_t ntiles) {
  const int smem = 2 * KTB + CB_NK * 2 * KTB + CB_NV * 2 * VTB + 2 * 2 * KTB;
  switch (mode) {
#define C(M) case M: cudaFuncSetAttribute(cbench<M>, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); \
    cbench<M><<<132, 256, smem>>>((int)ntiles, out.data_ptr<float>(), clk.data_ptr<int64_t>()); break;
    C(1081344) C(1376256) C(1867776) C(1146880)
  }
}
''' % (NK, NV)
src = "#include <torch/extension.h>\n#include <cuda_fp16.h>\n#include <cuda_bf16.h>\n" + helpers.split("namespace {", 1)[0] + "namespace {\n" + helpers.split("namespace {", 1)[1] + kern.replace("void run(", "}\nvoid run(", 1)
m = load_inline("cbench_v9", cpp_sources="void run(torch::Tensor out, torch::Tensor clk, int64_t mode, int64_t ntiles);",
                cuda_sources=src, functions=["run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
out = torch.zeros(132 * 256, device="cuda")
clk = torch.zeros(264, dtype=torch.int64, device="cuda")
NT = 168
MODES = {1081344: "head-il no-inplace", 1376256: "head-il no-inpl no resc", 1867776: "head-il no-inpl noresc nofsx", 1146880: "head-il no-inpl SS", 294912: "head-il no rescale", 557056: "head-il no S fence", 819200: "head-il no resc no S fence", 884736: "head-il SS no resc no S fence", 98304: "head-il + P smem (SS)", 163840: "head-il + keep P regs", 98320: "head-il SS one WG", 32768: "head-interleaved", 32784: "head-interleaved one WG", 100: "no wgmma no MUFU", 4096: "PV RS const A", 10240: "P store no fence", 18432: "P store no bar", 26624: "P store no fence no bar", 2048: "PV SS + P store", 2052: "PV SS + P store no MUFU", 2049: "P store v139 order", 2050: "P store + ping-pong", 256: "PV RS n64", 512: "PV SS n72", 1024: "PV RS n72 one head", 1280: "PV RS n64 one head", 1536: "PV SS n72 one head", 260: "PV RS n64 no MUFU", 516: "PV SS n72 no MUFU", 0: "v137 loop", 1: "v139 order", 3: "v139 + ping-pong", 2: "v137 + ping-pong", 4: "no MUFU", 5: "v139 no MUFU",
         8: "no max", 9: "v139 no max", 12: "no MUFU no max", 16: "one WG (v137)", 17: "one WG (v139)", 32: "no PV",
         64: "no QK", 96: "no wgmma", 36: "no MUFU no PV", 20: "one WG no MUFU", 13: "v139 no MUFU no max", 7: "v139 pp no MUFU"}
sel = [int(x) for x in sys.argv[1].split(",")] if len(sys.argv) > 1 else list(MODES)
for mode in sel:
    m.run(out, clk, mode, NT); torch.cuda.synchronize()
    ts = []
    for r in range(5):
        e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
        e0.record(); m.run(out, clk, mode, NT); e1.record(); torch.cuda.synchronize()
        ts.append(e0.elapsed_time(e1) * 1e3)
    c = clk.float()
    print(f"mode {mode:3d} {MODES[mode]:24s} kernel {min(ts):7.1f} us   clk/tile (WG clock) {c.mean().item() / NT:7.0f}   per-WG-iter {c.mean().item() / (NT / (1 if mode & 16 else 2)):7.0f}")
