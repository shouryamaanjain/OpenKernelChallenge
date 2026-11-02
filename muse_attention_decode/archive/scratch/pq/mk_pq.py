# v505 = v499 + PQ (two-plane precise queries, -DPQ=1 builds) and an optional PDL hook (ATTN_PDL macro) in attn8ys and attn8y,
# for the decode-layer session. With PQ = 0 and ATTN_PDL = 0 (this problem's build) the code is unchanged.
import re
src = open("/home/ubuntu/okc-work/muse_attention_decode/sub_v499.py").read()
def rep(old, new, cnt=1, region=None):
    global src
    if region:
        a, b = region
        i0 = src.index(a); i1 = src.index(b, i0)
        seg = src[i0:i1]
        n = seg.count(old)
        assert n == cnt, (n, old[:100])
        src = src[:i0] + seg.replace(old, new) + src[i1:]
    else:
        n = src.count(old)
        assert n == cnt, (n, old[:100])
        src = src.replace(old, new)
Y = ("__global__ void __launch_bounds__(512, 1) attn8y_kernel(Params p, int chunk) {", "// ---------------------------------------------------------------- batched verify sliding on 128-key tiles (attn8ys)")
YS = ("__global__ void __launch_bounds__(512, 1) attn8ys_kernel(Params p, int chunk) {", "\n}\n")
# PDL hook macro
rep("constexpr int QPL = PQ ? 2 : 1;   // query planes in shared memory",
    "constexpr int QPL = PQ ? 2 : 1;   // query planes in shared memory\n#ifndef ATTN_PDL\n#define ATTN_PDL 0   // 1: attn8y / attn8ys launched with programmatic stream serialization behind the qkv producer\n#endif")
for reg in (YS,):
    rep("  float* sct = reinterpret_cast<float*>(Q8 + 64 * 64);                   // [8][32][2] RoPE (cos, sin) of positions s .. s + 7",
        "  float* sct = reinterpret_cast<float*>(Q8 + QPL * 64 * 64);             // [8][32][2] RoPE (cos, sin) of positions s .. s + 7 (PQ: 2 planes)", region=reg)
    rep("""        if (isq) {   // Q8 row rr0, 16-byte chunk u of 4, 64B swizzle
          *reinterpret_cast<uint4*>(Q8 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4)) = w;
        } else {""",
        """        if (isq) {   // Q8 row rr0, 16-byte chunk u of 4, 64B swizzle
          *reinterpret_cast<uint4*>(Q8 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4)) = w;
          if (PQ) *reinterpret_cast<uint4*>(Q8 + 64 * 64 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4))
                      = make_uint4(resid4_e4m3(x[0], x[1], x[2], x[3], w.x), resid4_e4m3(x[4], x[5], x[6], x[7], w.y),
                                   resid4_e4m3(x[8], x[9], x[10], x[11], w.z), resid4_e4m3(x[12], x[13], x[14], x[15], w.w));
        } else {""", region=reg)
    rep("""      wgmma_ss_n128h(sh, dq, dk, 0);
      wgmma_ss_n128h(sh, dq + 2, dk + 2, 1);
    };""", """      wgmma_ss_n128h(sh, dq, dk, 0);
      wgmma_ss_n128h(sh, dq + 2, dk + 2, 1);
      if (PQ) {   // low query plane (+ 64 * 64 bytes = 256 descriptor units)
        wgmma_ss_n128h(sh, dq + 256, dk, 1);
        wgmma_ss_n128h(sh, dq + 258, dk + 2, 1);
      }
    };""", region=reg)
open("/home/ubuntu/okc-work/muse_attention_decode/scratch/pq/v505_stage1.py", "w").write(src)
print("stage1 ok")

# ---- stage 2: attn8y PQ, PDL hooks in both kernels, host shared-memory sizes
src = open("/home/ubuntu/okc-work/muse_attention_decode/scratch/pq/v505_stage1.py").read()
rep("  uint8_t* newkv = Q8 + 64 * 64;                                         // [8][128]: K 64 B, V 64 B",
    "  uint8_t* newkv = Q8 + QPL * 64 * 64;                                   // [8][128]: K 64 B, V 64 B (PQ: after 2 query planes)", region=Y)
rep("""        if (isq) {   // Q8 row rr0, 16-byte chunk u of 4, 64B swizzle
          *reinterpret_cast<uint4*>(Q8 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4)) = w;
        } else {""",
    """        if (isq) {   // Q8 row rr0, 16-byte chunk u of 4, 64B swizzle
          *reinterpret_cast<uint4*>(Q8 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4)) = w;
          if (PQ) *reinterpret_cast<uint4*>(Q8 + 64 * 64 + rr0 * 64 + ((u ^ ((rr0 >> 1) & 3)) << 4))
                      = make_uint4(resid4_e4m3(x[0], x[1], x[2], x[3], w.x), resid4_e4m3(x[4], x[5], x[6], x[7], w.y),
                                   resid4_e4m3(x[8], x[9], x[10], x[11], w.z), resid4_e4m3(x[12], x[13], x[14], x[15], w.w));
        } else {""", region=Y)
rep("""      wgmma_ss_n128h(sh, dq, dk, 0);
      wgmma_ss_n128h(sh, dq + 2, dk + 2, 1);
    };""", """      wgmma_ss_n128h(sh, dq, dk, 0);
      wgmma_ss_n128h(sh, dq + 2, dk + 2, 1);
      if (PQ) {   // low query plane (+ 64 * 64 bytes = 256 descriptor units)
        wgmma_ss_n128h(sh, dq + 256, dk, 1);
        wgmma_ss_n128h(sh, dq + 258, dk + 2, 1);
      }
    };""", region=Y)
for reg in (Y, YS):
    rep("""  if (tid < 384) {   // the consumers load the prologue rows
""", """  if (tid < 384) {   // the consumers load the prologue rows
    if (ATTN_PDL) asm volatile("griddepcontrol.wait;\\n" ::: "memory");   // the qkv producer's rows are visible
""", region=reg)
    rep("""  extern __shared__ __align__(1024) uint8_t smem[];
  uint8_t* ring = smem;""", """  extern __shared__ __align__(1024) uint8_t smem[];
  if (ATTN_PDL) asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");
  uint8_t* ring = smem;""", region=reg)
rep("""    const size_t smemy = (size_t)GSW * GWSLOT + 6 * H_VT + 2 * GSW * TW * 4 + 64 * 64 + 8 * 64 * 4""",
    """    const size_t smemy = (size_t)GSW * GWSLOT + 6 * H_VT + 2 * GSW * TW * 4 + QPL * 64 * 64 + 8 * 64 * 4""")
rep("""      const bool c11 = C == 4 && ((pt_prefetch >> 46) & 1) == 0 && (chunk + TW - 1) / TW * TW + 4 <= IDX11;   // 11 slots (bit 46: 10)""",
    """      const bool c11 = !PQ && C == 4 && ((pt_prefetch >> 46) & 1) == 0 && (chunk + TW - 1) / TW * TW + 4 <= IDX11;   // 11 slots (bit 46: 10; PQ: 10)""")
rep("""      const size_t smemw = (size_t)gsw * GWSLOT + 6 * H_VT + (size_t)idxn * 4 + 64 * 64 + 8 * 128""",
    """      const size_t smemw = (size_t)gsw * GWSLOT + 6 * H_VT + (size_t)idxn * 4 + QPL * 64 * 64 + 8 * 128""")
rep('load_inline("muse_attn_v499"', 'load_inline("muse_attn_v505"')
open("/home/ubuntu/okc-work/muse_attention_decode/sub_v505.py", "w").write(src)
print("v505 ok", len(src))
