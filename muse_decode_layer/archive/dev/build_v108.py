"""v108 = v107 + fused tail at M <= 2: after the experts the moe kernel runs the distributed combine, the unpooler (first
1024 rows, bf16 row-major, 8 rows per CTA bulk-copied into the idle weight ring by the producer warp) and the second
residual boundary, with two counter grid barriers -- replacing the unpooler GEMV and boundary_mc kernels."""
D = "/home/ubuntu/okc-work/muse_decode_layer/"
s = open(D + "sub_v107.py").read()


def sub1(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:120])
    s = s.replace(old, new)


s = s.replace("muse_layer_v107", "muse_layer_v108")
# ---- params
sub1("""  __nv_bfloat16* out;
  int* ctrl;
};""", """  __nv_bfloat16* out;
  int* ctrl;
  int tail;                   // M <= 2: unpooler (first 1024 rows) + second boundary fused after the combine
  const __nv_bfloat16* unpw;  // [1024][4096] bf16 unpooler rows
  const float* s1;            // residual stream after the attention boundary [M][8192]
  const float* a2;            // ffn residual coefficients
  const float* b2;
  const float* gpf;           // 1 + post_ffn_norm
  const float* gnx;           // 1 + next_pre_attn_norm
  float* s2o;                 // outputs: stream [M][8192] fp32, next hidden [M][8192] bf16
  __nv_bfloat16* hido;
  float4* zp;                 // the per-call workspace to clear (qkv accumulator + attention counters)
  int zn4;
  float* tpart;               // [128][2][4] per-CTA moment partials
  float* tf;                  // [2][1024] unpooler outputs
};""")
# one more mbarrier: the tail's unpooler rows
sub1("constexpr int NBARS = 4 * NSLOT + 2 * NPART;                   // full, empty, desc, bfull per slot; part full/empty",
     "constexpr int NBARS = 4 * NSLOT + 2 * NPART + 1;               // full, empty, desc, bfull per slot; part full/empty; tail")
# sched: small reduction scratch for the tail
sub1("  float ctopw[8 * TOPK];     // combine: routing weights of this CTA's first 8 tokens (t = b, b + G, ...)\n",
     "  float ctopw[8 * TOPK];     // combine: routing weights of this CTA's first 8 tokens (t = b, b + G, ...)\n"
     "  float tred[NCW][2][4];     // tail: per-warp moment partials\n  float tm1[2];              // tail: per-token sum of (a2 s1)^2 over this CTA's slice\n"
     "  float trs[2][2];           // tail: per-token rb, rs\n")

TAIL = r'''
// ---------------------------------------------------------------------------------------------
// Fused tail (M <= 2): after the distributed combine wrote this CTA's 32 features of every token's moe row,
// B1 (all rows complete) -> the unpooler rows [8b, 8b + 8) (bf16, in the ring since the producer's bulk copy) dotted
// with the moe rows -> tf, and this CTA's moment partials of the second boundary (|f'|^2, |a2 s1|^2 over its 64-feature
// s1 slice, <a2 s1, b2 f'>, |b2 f'|^2) -> B2 -> stream2 / hidden of features [64b, 64b + 64). Consumer warps only.
// ---------------------------------------------------------------------------------------------
constexpr int C_T1 = 13, C_T2 = 14;
__device__ __forceinline__ void tail_grid_sync(const Params& p, int idx, int tid) {
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  if (tid == 0) {
    asm volatile("red.release.gpu.global.add.s32 [%0], 1;" ::"l"(p.ctrl + idx) : "memory");
    while (ld_acquire(p.ctrl + idx) < (int)gridDim.x) __nanosleep(32);
  }
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
}
__device__ __forceinline__ float bdot8(const uint4& a, const uint4& b) {
  const __nv_bfloat162* x = reinterpret_cast<const __nv_bfloat162*>(&a);
  const __nv_bfloat162* y = reinterpret_cast<const __nv_bfloat162*>(&b);
  float s = 0.f;
#pragma unroll
  for (int q = 0; q < 4; q++) {
    const float2 u = __bfloat1622float2(x[q]), v = __bfloat1622float2(y[q]);
    s = fmaf(u.x, v.x, s);
    s = fmaf(u.y, v.y, s);
  }
  return s;
}
__device__ void tail_fused(const Params& p, Sched& S, const unsigned char* ring, uint32_t bars_s, int warp, int lane) {
  const int tid = warp * 32 + lane, b = blockIdx.x, M = p.M;
  tail_grid_sync(p, C_T1, tid);   // every CTA's moe slices are written
  if (b < 128) {
    mbar_wait(bars_s + (NBARS - 1) * 8, 0);   // this CTA's unpooler rows are in the ring
    const int row = 8 * b + warp;
    const __nv_bfloat16* wr = reinterpret_cast<const __nv_bfloat16*>(ring + warp * 8192);
    float acc0 = 0.f, acc1 = 0.f;
#pragma unroll 4
    for (int i = 0; i < 16; i++) {
      const int k = i * 256 + lane * 8;
      const uint4 w = *reinterpret_cast<const uint4*>(wr + k);
      acc0 += bdot8(w, __ldcg(reinterpret_cast<const uint4*>(p.out + k)));
      if (M > 1) acc1 += bdot8(w, __ldcg(reinterpret_cast<const uint4*>(p.out + 4096 + k)));
    }
#pragma unroll
    for (int o = 16; o > 0; o >>= 1) { acc0 += __shfl_xor_sync(FULL, acc0, o); acc1 += __shfl_xor_sync(FULL, acc1, o); }
    if (lane < M) {   // lane t: token t's moments over this warp's row
      const float f = lane == 0 ? acc0 : acc1;
      p.tf[lane * 1024 + row] = f;
      const float fp = f * __ldg(p.gpf + row), bf = __ldg(p.b2 + row) * fp;
      const float as = __ldg(p.a2 + row) * __ldcg(p.s1 + (size_t)lane * 8192 + row);
      S.tred[warp][lane][0] = fp * fp;
      S.tred[warp][lane][2] = as * bf;
      S.tred[warp][lane][3] = bf * bf;
    }
    // |a2 s1|^2 over this CTA's 64-feature slice: warp t < M, 2 features per lane
    if (warp < M) {
      const int j = 64 * b + 2 * lane;
      const float2 sv = __ldcg(reinterpret_cast<const float2*>(p.s1 + (size_t)warp * 8192 + j));
      const float2 av = __ldg(reinterpret_cast<const float2*>(p.a2 + j));
      float m1 = av.x * sv.x * av.x * sv.x + av.y * sv.y * av.y * sv.y;
#pragma unroll
      for (int o = 16; o > 0; o >>= 1) m1 += __shfl_xor_sync(FULL, m1, o);
      if (lane == 0) S.tm1[warp] = m1;
    }
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    if (tid < 4 * M) {   // thread (t, m): this CTA's partial m of token t
      const int t = tid >> 2, m = tid & 3;
      float v = 0.f;
      if (m == 1) v = S.tm1[t];
      else
#pragma unroll
        for (int w = 0; w < NCW; w++) v += S.tred[w][t][m];
      p.tpart[(b * 2 + t) * 4 + m] = v;
    }
  }
  tail_grid_sync(p, C_T2, tid);   // every CTA's tf rows and moment partials are written
  if (b < 128) {
    if (warp < M) {   // warp t: token t's totals over the 128 CTAs' partials
      float m[4] = {0.f, 0.f, 0.f, 0.f};
#pragma unroll
      for (int c = lane; c < 128; c += 32)
#pragma unroll
        for (int q = 0; q < 4; q++) m[q] += __ldcg(p.tpart + (c * 2 + warp) * 4 + q);
#pragma unroll
      for (int o = 16; o > 0; o >>= 1)
#pragma unroll
        for (int q = 0; q < 4; q++) m[q] += __shfl_xor_sync(FULL, m[q], o);
      if (lane == 0) {
        const float rb = rsqrtf(m[0] * (1.f / 8192.f) + 1e-8f);
        S.trs[warp][0] = rb;
        S.trs[warp][1] = rsqrtf((m[1] + 2.f * rb * m[2] + rb * rb * m[3]) * (1.f / 8192.f) + 1e-5f);
      }
    }
    asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
    if (tid < 64 * M) {   // thread (t, feature j of this CTA's 64)
      const int t = tid >> 6, j = 64 * b + (tid & 63);
      const float rb = S.trs[t][0], rs = S.trs[t][1];
      const float fp = j < 1024 ? __ldcg(p.tf + t * 1024 + j) * __ldg(p.gpf + j) : 0.f;
      const float o = __ldg(p.a2 + j) * __ldcg(p.s1 + (size_t)t * 8192 + j) + __ldg(p.b2 + j) * fp * rb;
      p.s2o[(size_t)t * 8192 + j] = o;
      p.hido[(size_t)t * 8192 + j] = __float2bfloat16(o * rs * __ldg(p.gnx + j));
    }
  }
  for (int i = b * (NCW * 32) + tid; i < p.zn4; i += gridDim.x * (NCW * 32)) p.zp[i] = make_float4(0.f, 0.f, 0.f, 0.f);
}

'''
anchor = "__global__ void __launch_bounds__(NTHREADS, 1) moe_kernel(const Params p,"
sub1(anchor, TAIL + anchor)
# barrier init: the tail barrier (count 1)
sub1("""    for (int b = 0; b < NPART; b++) {
      mbar_init(bars_s + (4 * NSLOT + b) * 8, NCW);
      mbar_init(bars_s + (4 * NSLOT + NPART + b) * 8, 1);
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");""",
"""    for (int b = 0; b < NPART; b++) {
      mbar_init(bars_s + (4 * NSLOT + b) * 8, NCW);
      mbar_init(bars_s + (4 * NSLOT + NPART + b) * 8, 1);
    }
    mbar_init(bars_s + (NBARS - 1) * 8, 1);
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");""")
# producer: after its last stage, bring this CTA's unpooler rows into the ring once the consumers are done with it
sub1("""    if (warp == W_PROD) {
      if (lane == 0) producer(p, S, descs, ring_s, bars_s, &tm1, &tm2);
      __syncwarp();
    } else if (warp == W_HELP) {""", """    if (warp == W_PROD) {
      if (lane == 0) producer(p, S, descs, ring_s, bars_s, &tm1, &tm2);
      __syncwarp();
      if (p.tail && blockIdx.x < 128) {
        asm volatile("bar.sync 4, %0;" ::"n"((NCW + 1) * 32) : "memory");   // consumers done with the ring
        if (lane == 0) {
          asm volatile("fence.proxy.async.shared::cta;" ::: "memory");
          const uint32_t tb = bars_s + (NBARS - 1) * 8;
          mbar_expect_tx(tb, 65536);
          tma_load_ef(ring_s, p.unpw + (size_t)blockIdx.x * 8 * 4096, 65536, tb, l2_evict_first());
        }
        __syncwarp();
      }
    } else if (warp == W_HELP) {""")
# consumers: the tail after the experts
sub1("""#ifndef DBG_NOCOMBINE
    if (p.ss) combine_dist(p, S, warp, lane);
    else combine(p, S, ring, warp, lane);
#endif""", """#ifndef DBG_NOCOMBINE
    if (p.tail) {
      if (blockIdx.x < 128) asm volatile("bar.arrive 4, %0;" ::"n"((NCW + 1) * 32) : "memory");   // ring free
      combine_dist(p, S, warp, lane);
      tail_fused(p, S, ring, bars_s, warp, lane);
    } else if (p.ss) combine_dist(p, S, warp, lane);
    else combine(p, S, ring, warp, lane);
#endif""")
# exit: clear the tail counters
sub1("""      p.ctrl[C_DQ] = 0;
      p.ctrl[C_DQ + 1] = 0;
      p.ctrl[C_EXIT] = 0;""", """      p.ctrl[C_DQ] = 0;
      p.ctrl[C_DQ + 1] = 0;
      p.ctrl[C_T1] = 0;
      p.ctrl[C_T2] = 0;
      p.ctrl[C_EXIT] = 0;""")
# the distributed combine's routing weights in the moeprep-routed path
sub1("""    for (int i = tid; i < npairs; i += NTHREADS) {
      const int le = __ldg(p.ids + i) - lstart;
      S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
    }""", """    for (int i = tid; i < npairs; i += NTHREADS) {
      const int le = __ldg(p.ids + i) - lstart;
      S.eid[i] = (unsigned)le < (unsigned)NEXP ? (unsigned char)le : (unsigned char)NEXP;
      if (p.ss) S.rtopw[i] = __ldg(p.topw + i);  // the distributed combine's routing weights
    }""")
# ---- host
old_sig = """                 torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss) {
  Params p;
  p.ss = (rik && x.size(0) <= 4 && ss.numel() > 0) ? ss.data_ptr<float>() : nullptr;  // distributed combine: M <= 4"""
sub1(old_sig, """                 torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss, int64_t tail, torch::Tensor unpw,
                 torch::Tensor s1, torch::Tensor a2, torch::Tensor b2, torch::Tensor gpf, torch::Tensor gnx, torch::Tensor s2o,
                 torch::Tensor hido, torch::Tensor zb, torch::Tensor tpart, torch::Tensor tf) {
  Params p;
  const bool tl = tail && x.size(0) <= 2;
  p.tail = tl ? 1 : 0;
  p.ss = ((rik && x.size(0) <= 4) || tl) && ss.numel() > 0 ? ss.data_ptr<float>() : nullptr;  // distributed combine
  if (tl) {
    p.unpw = (const __nv_bfloat16*)unpw.data_ptr(); p.s1 = s1.data_ptr<float>(); p.a2 = a2.data_ptr<float>();
    p.b2 = b2.data_ptr<float>(); p.gpf = gpf.data_ptr<float>(); p.gnx = gnx.data_ptr<float>(); p.s2o = s2o.data_ptr<float>();
    p.hido = (__nv_bfloat16*)hido.data_ptr(); p.zp = zb.numel() >= 4 ? (float4*)zb.data_ptr() : nullptr;
    p.zn4 = zb.numel() >= 4 ? (int)(zb.numel() / 4) : 0; p.tpart = tpart.data_ptr<float>(); p.tf = tf.data_ptr<float>();
  }""")
sub1("""                 torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss);""",
     """                 torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss, int64_t tail, torch::Tensor unpw,
                 torch::Tensor s1, torch::Tensor a2, torch::Tensor b2, torch::Tensor gpf, torch::Tensor gnx, torch::Tensor s2o,
                 torch::Tensor hido, torch::Tensor zb, torch::Tensor tpart, torch::Tensor tf);""")
# ---- python: tail tensors in the state, call sites
sub1('    st["nozb"] = torch.zeros(4, device=dev, dtype=torch.float32)\n',
     '    st["nozb"] = torch.zeros(4, device=dev, dtype=torch.float32)\n'
     '    st["unp1024"] = weights["unpooler"][:1024].contiguous()           # fused tail (M <= 2): bf16 row-major rows\n'
     '    st["tpart"] = torch.zeros(128 * 2 * 4, device=dev, dtype=torch.float32)\n'
     '    st["tf"] = torch.zeros(2 * 1024, device=dev, dtype=torch.float32)\n')
import re
n_calls = s.count(', st["mss"])\n')
print("moe_forward call sites:", n_calls)
s = s.replace(', st["mss"])\n', ', st["mss"], *_notail(st))\n')
s = s.replace("def kernel_fn(data, st):", '''_TAIL = int(os.environ.get("MUSE_TAIL", "1"))   # M <= 2: unpooler + second boundary fused into the moe kernel


def _notail(st):
    z = st["nozb"][:0]
    return (0, z, z, z, z, z, z, z, z, z, z, z)


def kernel_fn(data, st):''', 1)
open(D + "sub_v108.py", "w").write(s)
print("ok")

# ---- python: kernel_fn uses the fused tail at T <= 2
s = open(D + "sub_v108.py").read()


def sub2(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:100])
    s = s.replace(old, new)


sub2("""    if T <= GEMV_MAX_T and T > _RIKMAX:
        # moeprep routes (one warp per token, all tokens at once) and normalizes; the moe kernel reads the ids after its wait
        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h)
        _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], _MOERR,
                               logits, st["router_bias"], 0, st["mss"], *_notail(st))""",
"""    tail = _TAIL and T <= 2
    s2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    hid = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if T <= GEMV_MAX_T and T > _RIKMAX:
        # moeprep routes (one warp per token, all tokens at once) and normalizes; the moe kernel reads the ids after its wait
        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h)
        targs = ((1, st["unp1024"], s1, st["a2"], st["b2"], st["g_postffn"], st["g_next"], s2, hid, ws0, st["tpart"], st["tf"])
                 if tail else _notail(st))
        _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                               st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], _MOERR,
                               logits, st["router_bias"], 0, st["mss"], *targs)
        if tail:   # the unpooler and the second boundary ran inside the moe kernel
            return hid, s2, ids""")
sub2("""    s2 = torch.empty((T, HIDDEN), device=dev, dtype=torch.float32)
    hid = torch.empty((T, HIDDEN), device=dev, dtype=torch.bfloat16)
    if T <= 2:
        ext.boundary_mc(f, st["g_postffn"]""", """    if T <= 2:
        ext.boundary_mc(f, st["g_postffn"]""")
open(D + "sub_v108.py", "w").write(s)
print("python ok")
