# v324 = base + attn8q double-buffered V^T: each consumer warpgroup transposes its NEXT own tile's V (it + 2) into the
# other V^T buffer while this iteration's P.V + Q.K^T wgmmas run (between commit and wait), so the transpose leaves the
# softmax -> barrier -> P.V critical path (consumer microbenchmark: transposes cost ~25% of a tile). Shared memory:
# 8 V^T buffers (4 more), paid by 8 ring slots instead of 9 and the prologue-only new-row staging (kvstg) moved into the
# last ring slot (free until the main loop's gathers reach it).
import sys, re
src, dst = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1, text=None):
    global s
    t = s if text is None else text
    n = t.count(old)
    assert n == cnt, (n, old[:100])
    return t.replace(old, new)
s = rep("constexpr int QS = PQ ? 8 : 9;                 // ring slots", "constexpr int QS = 8;                          // ring slots")
a = s.index("template <int CREG>   // consumer registers after setmaxnreg")
z = s.index("// ---------------------------------------------------------------- q_len 8, one KV head per CTA", a)
k = s[a:z]
k = rep("""  uint8_t* vtp = ring + QS * QSLOT;                                      // [4][72][64] e4m3 V^T + ones rows, per consumer
  int* idxr = reinterpret_cast<int*>(vtp + 4 * VT_BYTES);""", """  uint8_t* vtp = ring + QS * QSLOT;                                      // [2][4][72][64] e4m3 V^T + ones rows, per consumer, double-buffered
  int* idxr = reinterpret_cast<int*>(vtp + 8 * VT_BYTES);""", text=k)
k = rep("""  uint8_t* kvstg = gs + nmine_max * 128;                                  // [NKV][128] bf16""",
"""  uint8_t* kvstg = ring + (QS - 1) * QSLOT;                               // [NKV][128] bf16 (prologue only: the last ring slot is free until the loop)""", text=k)
k = rep("""  float* RX = reinterpret_cast<float*>(kvstg + NKV * 128);""", """  float* RX = reinterpret_cast<float*>(gs + nmine_max * 128);""", text=k)
k = rep("""  for (int k = tid; k < 4 * 32; k += NTQ)   // V^T rows 64..71: e4m3 ones (row sums of P)""",
"""  for (int k = tid; k < 8 * 32; k += NTQ)   // V^T rows 64..71: e4m3 ones (row sums of P)""", text=k)
k = rep("""    const uint32_t vtw = smem_u32(vtp) + w * VT_BYTES;
    const uint64_t dvt = desc_sw64(vtw);""", """    const uint32_t vt0 = smem_u32(vtp) + w * VT_BYTES, vt1 = vt0 + 4 * VT_BYTES;   // V^T buffers of own tiles 0, 1 mod 2""", text=k)
k = rep("""    if (par < ntiles) mbar_wait_cta(full0 + 8 * par, 0);
    fence_async_smem();   // copies acquired through the barrier -> visible to the async proxy (wgmma reads K)
    issue_qk(par);
    wg_commit();
    wg_wait0();""", """    // V of the tile in ring slot `slot` -> V^T at `dst` (this warpgroup's 4 warps, 2 units each), then visible to wgmma
    auto transpose = [&](int slot, uint32_t dst) {
      const uint32_t sV = ring_u + slot * QSLOT + 2 * KT_BYTES;   // V half-slot: 128-byte rows of both heads
      uint32_t tv[2][4];
      #pragma unroll
      for (int ui = 0; ui < 2; ui++)
        asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
                     : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 2048 * ui));
      #pragma unroll
      for (int ui = 0; ui < 2; ui++) {
        const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
        const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\\n"
                     :: "r"(dst + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
      }
      fence_async_smem();   // these V^T stores -> async proxy (the P.V wgmma two iterations on reads them)
    };
    if (par < ntiles) mbar_wait_cta(full0 + 8 * par, 0);
    fence_async_smem();   // copies acquired through the barrier -> visible to the async proxy (wgmma reads K)
    issue_qk(par);
    wg_commit();
    if (par < ntiles) transpose(par, vt0);   // the first own tile's V^T while its Q.K^T runs
    wg_wait0();""", text=k)
old_loop_start = """    int sl = par;   // ring slot of tile it (it % QS), kept incrementally
    #pragma unroll 1
    for (int it = par; it < ntiles; it += 2) {
      const int sl2 = sl + 2 >= QS ? sl + 2 - QS : sl + 2;   // slot of tile it + 2
      // V tile (64 keys x 64 dims) of head h -> V^T (64 dim rows x 64 keys, K-major), keys in the S accumulator order:
      // both loads issued first, their permutes and stores after the softmax (the load latency hides behind it)
      uint32_t tv[2][4];
      {
        const uint32_t sV = ring_u + sl * QSLOT + 2 * KT_BYTES;   // V half-slot: 128-byte rows of both heads
        #pragma unroll
        for (int ui = 0; ui < 2; ui++)
          asm volatile("ldmatrix.sync.aligned.m8n8.x4.trans.shared.b16 {%0,%1,%2,%3}, [%4];\\n"
                       : "=r"(tv[ui][0]), "=r"(tv[ui][1]), "=r"(tv[ui][2]), "=r"(tv[ui][3]) : "r"(sV + ldo0 + 2048 * ui));
      }
      fence_u16(sh);"""
new_loop_start = """    int sl = par;   // ring slot of tile it (it % QS), kept incrementally
    int kb = 0;     // V^T buffer of tile it (own tile index mod 2)
    #pragma unroll 1
    for (int it = par; it < ntiles; it += 2, kb ^= 1) {
      const int sl2 = sl + 2 >= QS ? sl + 2 - QS : sl + 2;   // slot of tile it + 2
      const uint32_t vcur = kb ? vt1 : vt0, vnext = kb ? vt0 : vt1;
      fence_u16(sh);"""
k = rep(old_loop_start, new_loop_start, text=k)
old_mid = """      #pragma unroll
      for (int ui = 0; ui < 2; ui++) {
        const uint32_t e0 = __byte_perm(tv[ui][0], tv[ui][1], 0x6420), o0 = __byte_perm(tv[ui][0], tv[ui][1], 0x7531);
        const uint32_t e1 = __byte_perm(tv[ui][2], tv[ui][3], 0x6420), o1 = __byte_perm(tv[ui][2], tv[ui][3], 0x7531);
        asm volatile("stmatrix.sync.aligned.m8n8.x4.shared.b16 [%0], {%1,%2,%3,%4};\\n"
                     :: "r"(vtw + (sto0 ^ (16 * ui))), "r"(e0), "r"(o0), "r"(e1), "r"(o1) : "memory");
      }
      if (it + 2 < ntiles) mbar_wait_cta(full0 + 8 * sl2, ((it + 2) / QS) & 1);   // tile it + 2 landed
      fence_async_smem();          // this warpgroup's V^T stores and tile it + 2's copies -> async proxy (wgmma reads)
      named_bar(8 + w, 128);       // whole warpgroup: V^T complete, the slot's V reads done
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * sl);
      fence_u4(pr[0]); fence_u4(pr[1]);
      fence_f(o);
      wg_fence();
      wgmma_n72(o, pr[0], dvt);
      wgmma_n72(o, pr[1], dvt + 2);
      issue_qk(sl2);
      wg_commit();
      wg_wait0();"""
new_mid = """      if (it + 2 < ntiles) mbar_wait_cta(full0 + 8 * sl2, ((it + 2) / QS) & 1);   // tile it + 2 landed
      fence_async_smem();          // tile it + 2's copies -> async proxy (its Q.K^T reads K)
      named_bar(8 + w, 128);       // whole warpgroup: V^T(it) complete (transposed last iteration), softmax done
      if ((tid & 127) == 0) mbar_arrive(empty0 + 8 * sl);   // tile it's K (Q.K^T) and V (transpose) reads are done
      fence_u4(pr[0]); fence_u4(pr[1]);
      fence_f(o);
      wg_fence();
      {
        const uint64_t dv = desc_sw64(vcur);
        wgmma_n72(o, pr[0], dv);
        wgmma_n72(o, pr[1], dv + 2);
      }
      issue_qk(sl2);
      wg_commit();
      if (it + 2 < ntiles) transpose(sl2, vnext);   // the next own tile's V^T while the wgmmas run
      wg_wait0();"""
k = rep(old_mid, new_mid, text=k)
s = s[:a] + k + s[z:]
s = rep("""      const size_t smemq = QS * QSLOT + 4 * VT_BYTES + 2 * QS * TILE * 4 + QPL * 2 * 64 * 64 + 8 * 64 * 4 + 8 * 256 + (2 * QS + 2) * 8 + 64 + 128
                           + nmine * 128 + 32 * 128 + (size_t)2 * C * nmine * PSTR_H * 4;""",
"""      const size_t smemq = QS * QSLOT + 8 * VT_BYTES + 2 * QS * TILE * 4 + QPL * 2 * 64 * 64 + 8 * 64 * 4 + 8 * 256 + (2 * QS + 2) * 8 + 64 + 128
                           + nmine * 128 + (size_t)2 * C * nmine * PSTR_H * 4;""")
s = re.sub(r'load_inline\("muse_attn_v\d+[a-z0-9]*"', 'load_inline("muse_attn_' + dst.split('/')[-1].replace('sub_', '').replace('.py', '') + '"', s)
open(dst, "w").write(s)
print("ok")
