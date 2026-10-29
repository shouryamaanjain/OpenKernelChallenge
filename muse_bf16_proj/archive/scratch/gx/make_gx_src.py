# Build src/wqx_gx.cu = src/wqx_body.cu + GX: K split S >= 3 over plain-launched CTAs with a global-memory
# reduce-scatter epilogue (replaces the S = 4 cluster-pair + LL design). Owner of n8 token block i (16 blocks):
# rank r with (r*16)/S <= i < ((r+1)*16)/S. Every consumer thread stores the 16 B of each non-owned block to
# stg[rt][src][block][h][thread] (st.global.cg), its warpgroup publishes flg[(rt S + src) 2 + h] = call epoch
# (bar.sync + st.release.gpu), the owner warpgroup acquire-polls the S - 1 partner flags, adds their blocks in source
# order (ld.global.cg), rounds once to BF16 and stores directly. Exact (FP32 sums, one rounding).
import re, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
s = open(root + 'src/wqx_body.cu').read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:80], s.count(old))
    s = s.replace(old, new)
rep('  static_assert(S == 1 || S == 2 || S == 4, "wqx: S = 1, 2 or 4");\n  static_assert(S != 4 || ((ABL & 131072) && !(ABL & (1048576 | 536870912 | 1073741824 | 65536 | 16777216))),\n                "S = 4 needs ST and no WATCH / XM / PR / DS / DSW (the epoch helper uses warp 10)");',
    '  static_assert(S >= 1 && S <= 8, "wqx: S = 1 .. 8");\n  constexpr bool GX = S >= 3;   // global reduce-scatter K split (plain launch)\n  static_assert(!GX || !(ABL & (1048576 | 536870912 | 1073741824 | 16)), "GX: no WATCH / XM / PR / no-reduction diagnostic (warp 10 takes the epoch)");')
rep('using GG = Geo<WS, XS, CH, NORECV, S == 4 ? 16384 : 32768>;', 'using GG = Geo<WS, XS, CH, NORECV, S >= 3 ? 16384 : 32768>;')
rep('mbar_expect_tx(s2u(&rbar[8 * i]), (S >= 2 && !(ABL & 16)) ? (S == 4 ? HALF / 2 : HALF) : 0);', 'mbar_expect_tx(s2u(&rbar[8 * i]), (S == 2 && !(ABL & 16)) ? HALF : 0);')
rep('    if (S == 4) mbar_init(s2u(epbar), 1);', '    if (GX) mbar_init(s2u(epbar), 1);')
rep('  if (S >= 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");', '  if (S == 2) asm volatile("barrier.cluster.arrive.relaxed.aligned;" ::: "memory");')
rep('    if (S == 4 && warp == NCW + 2 && lane == 0 && !(ABL & 16)) {', '    if (GX && warp == NCW + 2 && lane == 0) {')
# epilogue: replace the S = 4 branch head with the GX epilogue
old_head = '  if constexpr (S == 4) {\n    if constexpr (ABL & 16) {   // diagnostic: no reduction, every CTA stores its own partial of its quarter'
assert s.count(old_head) == 1
gx = r'''  if constexpr (GX) {
    mbar_wait(s2u(epbar), 0);
    const unsigned ep = lds32(s2u(epw));
    const int own0 = (ks * 16) / S, own1 = ((ks + 1) * 16) / S;
    // send: the 16 B of every non-owned n8 block (acc[4 i .. 4 i + 3]) to stg[rt][ks][i][h][t]
    float* sp = p.stg + ((size_t)(rt * S + ks) * 32 + h) * 512 + t * 4;
#pragma unroll
    for (int i = 0; i < 16; i++) {
      if (i < own0 || i >= own1)
        asm volatile("st.global.cg.v4.f32 [%0], {%1, %2, %3, %4};" :: "l"(sp + i * 1024), "f"(acc[4 * i]), "f"(acc[4 * i + 1]),
                     "f"(acc[4 * i + 2]), "f"(acc[4 * i + 3]) : "memory");
    }
    asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
    if (tid == 0) WQX_TS(3)
    if (t == 0) {
      asm volatile("fence.acq_rel.gpu;" ::: "memory");
      asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(p.flg + (rt * S + ks) * 2 + h), "r"(ep) : "memory");
      // acquire every partner's flag of this warpgroup half (bounded spin: a stuck partner gives wrong output, no hang)
      for (int s2 = 0; s2 < S; s2++) {
        if (s2 == ks) continue;
        const unsigned* fp = p.flg + (rt * S + s2) * 2 + h;
        unsigned v, n = 0;
        do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(v) : "l"(fp) : "memory"); } while (v != ep && ++n < (1u << 26));
      }
    }
    asm volatile("bar.sync %0, 128;" :: "r"(1 + h) : "memory");
    if (tid == 0) WQX_TS(4)
    // receive: owned blocks, partners in rank order
#pragma unroll
    for (int i = 0; i < 16; i++) {
      if (i >= own0 && i < own1) {
        for (int s2 = 0; s2 < S; s2++) {
          if (s2 == ks) continue;
          float4 r;
          asm volatile("ld.global.cg.v4.f32 {%0, %1, %2, %3}, [%4];" : "=f"(r.x), "=f"(r.y), "=f"(r.z), "=f"(r.w)
                       : "l"(p.stg + ((size_t)(rt * S + s2) * 32 + h) * 512 + t * 4 + i * 1024) : "memory");
          acc[4 * i] += r.x; acc[4 * i + 1] += r.y; acc[4 * i + 2] += r.z; acc[4 * i + 3] += r.w;
        }
      }
    }
    // BF16 (one rounding of the FP32 sum): lanes g, g ^ 1 swap one value so each holds a row pair of one token
    {
      const int g = lane >> 2, cc = lane & 3;
      const bool odd = g & 1;
      const int rp = 8 * w4 + (g >> 1);
#pragma unroll
      for (int i = 0; i < 16; i++) {
        if (i >= own0 && i < own1) {
          const float* v = acc + 4 * i;
          const int tk = 8 * i + 2 * cc + (odd ? 1 : 0);
          const float x0 = __shfl_xor_sync(0xffffffffu, odd ? v[0] : v[1], 4);
          const float x2 = __shfl_xor_sync(0xffffffffu, odd ? v[2] : v[3], 4);
          const __nv_bfloat162 lo = odd ? __floats2bfloat162_rn(x0, v[1]) : __floats2bfloat162_rn(v[0], x0);
          const __nv_bfloat162 hi = odd ? __floats2bfloat162_rn(x2, v[3]) : __floats2bfloat162_rn(v[2], x2);
          if (tk < p.m) {
            uint32_t* o = (uint32_t*)(p.out + (size_t)tk * p.N + rt * 128 + 64 * h) + rp;
            asm volatile("st.global.u32 [%0], %1;" :: "l"(o), "r"(*(const uint32_t*)&lo) : "memory");
            asm volatile("st.global.u32 [%0], %1;" :: "l"(o + 4), "r"(*(const uint32_t*)&hi) : "memory");
          }
        }
      }
    }
  } else if constexpr (S == 4) {
    if constexpr (ABL & 16) {   // diagnostic: no reduction, every CTA stores its own partial of its quarter'''
s = s.replace(old_head, gx)
# final cluster barrier only for the cluster-pair designs; the GX epilogue has no TMA store
rep('  if (!DS && !DSW && t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // TMA stores read out',
    '  if (!GX && !DS && !DSW && t == 0) asm volatile("cp.async.bulk.wait_group.read 0;" ::: "memory");   // TMA stores read out')
rep('  if constexpr (S == 4 || (S == 2 && (ABL & 268435456))) {', '  if constexpr (S == 2 && (ABL & 268435456)) {')
# host: S range, staging size, no cluster for GX
rep('  TORCH_CHECK(S == 1 || S == 2 || S == 4, "wqx: S = 1, 2 or 4");\n  if (S == 4) {\n    TORCH_CHECK(stg.numel() >= (int64_t)RT * 4 * 2 * 2 * 4096 && stg.scalar_type() == torch::kFloat32, "wqx: S = 4 staging buffer (LL words; zeroed once: epoch 0 never matches)");',
    '  TORCH_CHECK(S >= 1 && S <= 8, "wqx: S = 1 .. 8");\n  if (S >= 3) {\n    TORCH_CHECK(stg.numel() >= (int64_t)RT * S * 16384 && stg.scalar_type() == torch::kFloat32, "wqx: GX staging buffer [RT][S][16][2][128][4] FP32");')
rep('    TORCH_CHECK(sync.numel() >= (int64_t)G * 3 && sync.scalar_type() == torch::kInt32, "wqx: S = 4 sync buffer (zeroed once)");',
    '    TORCH_CHECK(sync.numel() >= (int64_t)G * 3 && sync.scalar_type() == torch::kInt32, "wqx: GX sync buffer: G ticks + 2 G flags (zeroed once; epoch 0 never matches)");')
rep('    using GG = wqx::Geo<ws, xs, ((ab) & 262144) ? 2 : 1, ((ab) & 16) && ((ab) & 131072), (s) == 4 ? 16384 : 32768>;',
    '    using GG = wqx::Geo<ws, xs, ((ab) & 262144) ? 2 : 1, ((ab) & 16) && ((ab) & 131072), (s) >= 3 ? 16384 : 32768>;')
rep('    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = (s) >= 2 ? 2 : 1;',
    '    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = (s) == 2 ? 2 : 1;')
rep('    cfg.attrs = at; cfg.numAttrs = s > 1 ? 1 : 0;', '    cfg.attrs = at; cfg.numAttrs = (s) == 2 ? 1 : 0;')
s = s.replace('// wqx (agent_m128b, Oct 28):', '// wqx + GX (Oct 29: K split S >= 3 with a global reduce-scatter epilogue, see the GX branch) (agent_m128b, Oct 28):', 1)
open(root + 'src/wqx_gx.cu', 'w').write(s)
print('wrote src/wqx_gx.cu', len(s))
