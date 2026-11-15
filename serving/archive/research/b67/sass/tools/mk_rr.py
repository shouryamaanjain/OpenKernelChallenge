import sys
p=sys.argv[1]; s=open(p).read()
def rep(a,b):
    global s
    assert s.count(a)==1,(a[:70],s.count(a)); s=s.replace(a,b)
NEW=r'''
// cp.async.wait_group with a run-time count. Counts past the last case wait for more groups, never fewer.
__device__ __forceinline__ void cp_async_wait_le(int n) {
  switch (n < 31 ? n : 31) {
#define CPW_(i)                                               \
  case i:                                                     \
    asm volatile("cp.async.wait_group " #i ";" ::: "memory"); \
    break;
    CPW_(0) CPW_(1) CPW_(2) CPW_(3) CPW_(4) CPW_(5) CPW_(6) CPW_(7)
    CPW_(8) CPW_(9) CPW_(10) CPW_(11) CPW_(12) CPW_(13) CPW_(14) CPW_(15)
    CPW_(16) CPW_(17) CPW_(18) CPW_(19) CPW_(20) CPW_(21) CPW_(22) CPW_(23)
    CPW_(24) CPW_(25) CPW_(26) CPW_(27) CPW_(28) CPW_(29) CPW_(30)
    default:
      asm volatile("cp.async.wait_group 31;" ::: "memory");
      break;
#undef CPW_
  }
}

// The route-row combine. Every input of a token comes through shared memory, requested so far ahead that no wait
// covers a request of the iteration before (a register loaded in one iteration and moved at the loop's back edge
// stalled every token for the load's latency):
//  - row lists: CLC tokens per request (one per lane, 32 B each), two buffers; chunk c + 1 is requested when the warp
//    starts on chunk c, so it is CLC - CLA tokens old at least when the first of its tokens is staged;
//  - z rows and routing weights: a ring of CRS route slots per warp, up to CLA tokens staged ahead of the token in
//    process, one cp.async group per token with routes; the token's FIFO entry (lane q % CLA) keeps its first slot,
//    route mask and group;
//  - a token without local routes takes no slot, no group and no barrier: its output slice is a zero row. The row
//    lists are the same in every warp, so the 8 warps run the same sequence of routed tokens and their sums of
//    squares alternate by its count: routed token n + 1's barrier separates the readers of n from the writers of n + 2.
// The per-token arithmetic is combine()'s, expression for expression.
constexpr int CRS = 2 * TOPK;  // route slots per warp
constexpr int CLA = 16;        // tokens staged ahead, at most
constexpr int CLC = 32;        // tokens per row-list request
static_assert((CRS & (CRS - 1)) == 0 && (CLA & (CLA - 1)) == 0 && CLA < CLC, "combine_rr rings");
constexpr int CR_ZB = NCW * CRS * 64 * 16;       // [warp][slot][half][32 lanes] uint4
constexpr int CR_LB = NCW * 2 * CLC * TOPK * 4;  // [warp][buffer][token][TOPK] int
constexpr int CR_WB = NCW * CRS * 4;             // [warp][slot] float
static_assert(!ROUTE_ROWS || CR_ZB + CR_LB + CR_WB <= NSLOT * SLOT, "combine_rr staging inside the ring");

__device__ void combine_rr(const Params& p, Sched& S, unsigned char* ring, int warp, int lane) {
  constexpr int FPW = HD / NCW;  // features per warp
  const int f = warp * FPW + lane * 16;
  float pw[16];
#pragma unroll
  for (int q = 0; q < 16; q += 4) {
    const float4 v = *reinterpret_cast<const float4*>(S.postw + f + q);
    pw[q] = v.x;
    pw[q + 1] = v.y;
    pw[q + 2] = v.z;
    pw[q + 3] = v.w;
  }
  const __nv_bfloat16* zbase = p.zbuf + S.coff + f;
  uint4* zs = reinterpret_cast<uint4*>(ring) + warp * CRS * 64;
  int* lists = reinterpret_cast<int*>(ring + CR_ZB) + warp * 2 * CLC * TOPK;
  float* tws = reinterpret_cast<float*>(ring + CR_ZB + CR_LB) + warp * CRS;
  const int tok0 = __ldg(p.launch_tokens + p.launch);
  const int ntok = __ldg(p.launch_tokens + p.launch + 1) - tok0;
  const int G = gridDim.x, b = blockIdx.x;
  if (b >= ntok) return;
  const int nj = (ntok - b + G - 1) / G;  // this CTA's tokens: tok0 + b + j G, j < nj
  // the ring is shared: no warp stages into it before every consumer warp of the CTA is done with its last unit
  asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
  int gc = 0;            // cp.async groups committed (the same count in every lane)
  int lg0 = 0, lg1 = 0;  // the group of the request of each row-list buffer
  auto req_list = [&](int c) {
    const int j = c * CLC + lane;
    if (j < nj) {
      const int* src = p.token_rows + (tok0 + b + j * G) * TOPK;
      int* dst = lists + (c & 1) * CLC * TOPK + lane * TOPK;
      cp_async16_ca(smem_u32(dst), src);
      cp_async16_ca(smem_u32(dst + 4), src + 4);
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
    if (c & 1)
      lg1 = gc;
    else
      lg0 = gc;
    gc++;
  };
  auto list_of = [&](int j) { return lists + ((j / CLC) & 1) * CLC * TOPK + (j % CLC) * TOPK; };
  req_list(0);
  req_list(1);
  cp_async_wait_le(gc - 1 - lg0);
  __syncwarp();
  int js = 0, used = 0, head = 0;  // next token to stage, route slots in use, next free slot
  int fmeta = 0, fgid = 0;         // FIFO entry (lane q % CLA) of staged token q: first slot | okm << 8, its group
  auto stage = [&](int jp) {
    while (js < nj && js - jp < CLA) {
      if (js % CLC == 0 && js > 0) {  // the first token of a row-list chunk: its request is complete long since
        cp_async_wait_le(gc - 1 - (((js / CLC) & 1) ? lg1 : lg0));
        __syncwarp();
      }
      const int row = lane < TOPK ? list_of(js)[lane] : -1;
      const unsigned okm = __ballot_sync(FULL, row >= 0);
      const int span = okm ? 32 - __clz(okm) : 0;  // slots: routes 0 .. highest local one
      if (used + span > CRS) break;
      if (okm) {
#pragma unroll 1
        for (unsigned m = okm; m; m &= m - 1) {
          const int r = __ffs(m) - 1;
          const uint4* z = route_z(zbase, row, r);
          uint4* d = zs + ((head + r) & (CRS - 1)) * 64 + lane;
          cp_async16(smem_u32(d), z);
          cp_async16(smem_u32(d + 32), z + 1);
        }
        if (row >= 0) cp_async4(smem_u32(tws + ((head + lane) & (CRS - 1))), p.topw + row);
        asm volatile("cp.async.commit_group;" ::: "memory");
      }
      if (lane == (js & (CLA - 1))) {
        fmeta = head | (int)(okm << 8);
        fgid = gc;
      }
      if (okm) gc++;
      head = (head + span) & (CRS - 1);
      used += span;
      js++;
    }
  };
  stage(0);
  int rc = 0;  // routed tokens done: the parity of the sums of squares
#pragma unroll 1
  for (int jp = 0; jp < nj; jp++) {
    if (jp % CLC == 0 && jp > 0) req_list(jp / CLC + 1);  // into the buffer of chunk jp / CLC - 1, now done with
    const int meta = __shfl_sync(FULL, fmeta, jp & (CLA - 1)), gid = __shfl_sync(FULL, fgid, jp & (CLA - 1));
    const unsigned okm = (unsigned)meta >> 8;
    const int s0 = meta & 0xFF;
    uint4* op = reinterpret_cast<uint4*>(p.out + (size_t)(tok0 + b + jp * G) * HD + f);
    if (okm) {
      cp_async_wait_le(gc - 1 - gid);
      float* cred = S.cred[rc & 1][warp];
#pragma unroll 1
      for (unsigned m = okm; m; m &= m - 1) {
        const int r = __ffs(m) - 1;
        uint4* st = zs + ((s0 + r) & (CRS - 1)) * 64 + lane;
        uint4 z0 = st[0], z1 = st[32];
        for (int ns = 32; __any_sync(FULL, has_sent8(z0, z1)); ns = min(ns * 2, 128)) {  // not written yet
          const uint4* zb = reinterpret_cast<const uint4*>(zbase + (size_t)list_of(jp)[r] * HD);  // (retry path only)
          __nanosleep(ns);
          z0 = __ldcg(zb);
          z1 = __ldcg(zb + 1);
          st[0] = z0;
          st[32] = z1;
        }
        const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(&z0);
        float s = 0.f;
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const float2 a = __bfloat1622float2(zz[q]);
          const float ax = a.x * pw[2 * q], ay = a.y * pw[2 * q + 1];
          s += ax * ax + ay * ay;
        }
        zz = reinterpret_cast<const __nv_bfloat162*>(&z1);
#pragma unroll
        for (int q = 0; q < 4; q++) {
          const float2 a = __bfloat1622float2(zz[q]);
          const float ax = a.x * pw[8 + 2 * q], ay = a.y * pw[9 + 2 * q];
          s += ax * ax + ay * ay;
        }
#pragma unroll
        for (int o = 16; o > 0; o >>= 1)
          s += __shfl_xor_sync(FULL, s, o);
        if (lane == 0) cred[r] = s;
      }
      asm volatile("bar.sync 1, %0;" ::"n"(NCW * 32) : "memory");
      float coef = 0.f;
      if (okm >> lane & 1) {
        float tot = 0.f;
#pragma unroll
        for (int ww = 0; ww < NCW; ww++)
          tot += S.cred[rc & 1][ww][lane];
        const float topw = tws[(s0 + lane) & (CRS - 1)];
        coef = topw * rsqrtf(tot * (1.f / HD) + 1e-8f);
      }
      float o[16];
#pragma unroll
      for (int q = 0; q < 16; q++)
        o[q] = 0.f;
#pragma unroll 1
      for (unsigned m = okm; m; m &= m - 1) {
        const int r = __ffs(m) - 1;
        const float cf = __shfl_sync(FULL, coef, r);
        const uint4* st = zs + ((s0 + r) & (CRS - 1)) * 64 + lane;
        const uint4 z[2] = {st[0], st[32]};
        const __nv_bfloat162* zz = reinterpret_cast<const __nv_bfloat162*>(z);
#pragma unroll
        for (int q = 0; q < 8; q++) {
          const float2 a = __bfloat1622float2(zz[q]);
          o[2 * q] += cf * (a.x * pw[2 * q]);
          o[2 * q + 1] += cf * (a.y * pw[2 * q + 1]);
        }
      }
      uint4 ov[2];
      __nv_bfloat162* oh = reinterpret_cast<__nv_bfloat162*>(ov);
#pragma unroll
      for (int q = 0; q < 8; q++)
        oh[q] = __floats2bfloat162_rn(o[2 * q], o[2 * q + 1]);
      op[0] = ov[0];
      op[1] = ov[1];
      rc++;
      used -= 32 - __clz(okm);
    } else {  // no local route: a zero row (combine() stores the bf16 pack of 0.f, the same bits), no barrier
      op[0] = make_uint4(0u, 0u, 0u, 0u);
      op[1] = make_uint4(0u, 0u, 0u, 0u);
    }
    stage(jp + 1);
  }
  asm volatile("cp.async.wait_all;" ::: "memory");  // (row-list requests past the last token: empty)
}
'''
rep('''
// warp 0 at kernel start: the expert order and schedule (build_order)''', NEW+'''
// warp 0 at kernel start: the expert order and schedule (build_order)''')
rep('''    combine(p, S, ring, warp, lane);
  }''','''    if constexpr (ROUTE_ROWS)
      combine_rr(p, S, ring, warp, lane);
    else
      combine(p, S, ring, warp, lane);
  }''')
open(p,'w').write(s)
