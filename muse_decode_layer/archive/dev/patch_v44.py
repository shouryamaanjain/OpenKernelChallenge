"""sub_v44 = sub_v43 + MoE distributed combine for M <= 32: W2 epilogues accumulate each pair's sum of squares of z with
atomics and publish the per-expert W2 counters with release semantics; every CTA (128 slices of 32 features) then
combines its slice for all tokens as soon as the token's experts are done (acquire polls on the counters), instead of
one CTA per token polling z rows through the helper. The last CTA re-zeroes the sums for the next call."""
import sys
SRC = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v43.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v44.py"
s = open(SRC).read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:100])
    s = s.replace(old, new)


for a in ("", "_attn", "_moe", "_moetr", "_moetr2"):
    s = s.replace(f'"muse_layer_v43{a}"', f'"muse_layer_v44{a}"')
sub1("  int rik;                    // route in-kernel (M <= 32)\n",
     "  int rik;                    // route in-kernel (M <= 32)\n"
     "  float* ss;                  // rik: per-pair sum of squares of z (zero at rest), for the distributed combine\n")
sub1("  int early;                 // stages already issued by warp 0 before the role split (0 or 1)\n",
     "  int early;                 // stages already issued by warp 0 before the role split (0 or 1)\n"
     "  float rtopw[32 * TOPK];    // rik: routing weights of every token\n")
# A-unit epilogue: sums of squares + release counter for W2
sub1("""    if (pb >= 0) {
      p.zbuf[(size_t)pb * HD + f0] = to_bf16(v[1] * w0);
      p.zbuf[(size_t)pb * HD + f1] = to_bf16(v[3] * w1);
    }
  }
  __syncwarp();
  if (lane == 0) atomicAdd(p.ctrl + (d.kind == 1 ? C_CNT1 : C_CNT2) + d.e, 1);
}""", """    if (pb >= 0) {
      p.zbuf[(size_t)pb * HD + f0] = to_bf16(v[1] * w0);
      p.zbuf[(size_t)pb * HD + f1] = to_bf16(v[3] * w1);
    }
    if (p.ss) {  // this unit's 16 features of each pair's z: partial sum of squares (of the stored bf16 values)
      float sa = 0.f, sb = 0.f;
      if (pa >= 0) {
        const float z0 = __bfloat162float(to_bf16(v[0] * w0)), z1 = __bfloat162float(to_bf16(v[2] * w1));
        sa = z0 * z0 + z1 * z1;
      }
      if (pb >= 0) {
        const float z0 = __bfloat162float(to_bf16(v[1] * w0)), z1 = __bfloat162float(to_bf16(v[3] * w1));
        sb = z0 * z0 + z1 * z1;
      }
#pragma unroll
      for (int o = 4; o < 32; o <<= 1) { sa += __shfl_xor_sync(FULL, sa, o); sb += __shfl_xor_sync(FULL, sb, o); }
      if (g == 0) {
        if (pa >= 0) atomicAdd(p.ss + pa, sa);
        if (pb >= 0) atomicAdd(p.ss + pb, sb);
      }
    }
  }
  __syncwarp();
  if (lane == 0) {
    if (d.kind == 1) atomicAdd(p.ctrl + C_CNT1 + d.e, 1);
    else asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + C_CNT2 + d.e) : "memory");
  }
}""")
# W-unit W2 epilogue: sums of squares
sub1("""        if (col < d.ncols) {
          const size_t row = (size_t)S.pairs[base + col] * HD;
          p.zbuf[row + f] = to_bf16(acc[4 * j + h] * w0);
          p.zbuf[row + f + 8] = to_bf16(acc[4 * j + 2 + h] * w1);
        }""", """        float sq = 0.f;
        if (col < d.ncols) {
          const size_t row = (size_t)S.pairs[base + col] * HD;
          const __nv_bfloat16 z0 = to_bf16(acc[4 * j + h] * w0), z1 = to_bf16(acc[4 * j + 2 + h] * w1);
          p.zbuf[row + f] = z0;
          p.zbuf[row + f + 8] = z1;
          sq = __bfloat162float(z0) * __bfloat162float(z0) + __bfloat162float(z1) * __bfloat162float(z1);
        }
        if (p.ss) {
#pragma unroll
          for (int o = 4; o < 32; o <<= 1) sq += __shfl_xor_sync(FULL, sq, o);
          if (g == 0 && col < d.ncols) atomicAdd(p.ss + S.pairs[base + col], sq);
        }""")
sub1("""      } else if (lane == 0) {
        atomicAdd(p.ctrl + C_CNT2 + d.e, WMT);
      }""", """      } else if (lane == 0) {
        asm volatile("red.release.gpu.global.add.s32 [%0], %1;" ::"l"(p.ctrl + C_CNT2 + d.e), "r"(WMT) : "memory");
      }""")
# routing: keep all tokens' weights
sub1("        if (t == (int)blockIdx.x) S.ctopw[lane] = w;  // the combine's weights (M <= 32 < grid: <= one token per CTA)\n",
     "        if (t == (int)blockIdx.x) S.ctopw[lane] = w;  // the combine's weights (M <= 32 < grid: <= one token per CTA)\n"
     "        S.rtopw[t * TOPK + lane] = w;\n")
# distributed combine
DIST = r'''
// M <= 32: every CTA b < 128 combines features [32 b, 32 b + 32) of every token; thread = (token, 4 features). A pair's
// z rows and sum of squares are complete once its expert's W2 counter reaches its target (release by the epilogues).
__device__ void combine_dist(const Params& p, Sched& S, int warp, int lane) {
  const int b = blockIdx.x;
  if (b >= HD / 32) return;
  const int i = warp * 32 + lane, t = i >> 3, f = b * 32 + (i & 7) * 4;
  if (t >= p.M) return;
  float o[4] = {0.f, 0.f, 0.f, 0.f};
  const uint2 sv = make_uint2(SENT2, SENT2);
#pragma unroll 1
  for (int j = 0; j < TOPK; j++) {
    const int e = S.eid[t * TOPK + j];
    if (e >= NEXP) continue;
    const int target = NMT2 * S.nche[e];
    for (int ns = 32; ld_acquire(p.ctrl + C_CNT2 + e) < target; ns = min(ns * 2, 256)) __nanosleep(ns);
    const int pair = t * TOPK + j;
    const float cf = S.rtopw[pair] * rsqrtf(__ldcg(p.ss + pair) * (1.f / HD) + 1e-8f);
    uint2* zp = reinterpret_cast<uint2*>(p.zbuf + (size_t)pair * HD + f);
    const uint2 z = __ldcg(zp);
    const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(&z);
    const float2 a0 = __bfloat1622float2(zz[0]), a1 = __bfloat1622float2(zz[1]);
    o[0] += cf * a0.x; o[1] += cf * a0.y; o[2] += cf * a1.x; o[3] += cf * a1.y;
    *zp = sv;  // restore the sentinels of this slice for the next call
    *reinterpret_cast<uint2*>(p.inter + (size_t)pair * HD + f) = sv;
  }
  __align__(8) __nv_bfloat162 ov[2];
  ov[0] = __floats2bfloat162_rn(o[0], o[1]);
  ov[1] = __floats2bfloat162_rn(o[2], o[3]);
  *reinterpret_cast<uint2*>(p.out + (size_t)t * HD + f) = *reinterpret_cast<uint2*>(ov);
}
'''
sub1("// out[t] = sum over t's local slots of topw * z / rms(z).", DIST + "\n// out[t] = sum over t's local slots of topw * z / rms(z).")
sub1("""#ifndef DBG_NOCOMBINE
    combine(p, S, ring, warp, lane);
#endif""", """#ifndef DBG_NOCOMBINE
    if (p.ss) combine_dist(p, S, warp, lane);
    else combine(p, S, ring, warp, lane);
#endif""")
sub1("""      p.ctrl[C_XPREP] = 0;
      p.ctrl[C_DQ] = 0;""", """      p.ctrl[C_XPREP] = 0;
      if (p.ss) for (int i = 0; i < p.M * TOPK; i++) p.ss[i] = 0.f;
      p.ctrl[C_DQ] = 0;""")
# host
sub1("""                 torch::Tensor logits, torch::Tensor rbias, int64_t rik) {
  Params p;""", """                 torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss) {
  Params p;
  p.ss = (rik && ss.numel() > 0) ? ss.data_ptr<float>() : nullptr;""")
sub1("""                 torch::Tensor logits, torch::Tensor rbias, int64_t rik);""",
     """                 torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss);""")
sub1('''                               logits, st["router_bias"], 1)''', '''                               logits, st["router_bias"], 1, st["mss"])''')
sub1('''                               pr, st["router_bias"], 0)''', '''                               pr, st["router_bias"], 0, st["mss"])''')
sub1('''    st["mctrl"] = torch.zeros((128,), dtype=torch.int32, device=dev)\n''',
     '''    st["mctrl"] = torch.zeros((128,), dtype=torch.int32, device=dev)\n    st["mss"] = torch.zeros((SIB_MAX_M * 8,), dtype=torch.float32, device=dev)\n''')
open(OUT, "w").write(s)
print("wrote", OUT)
