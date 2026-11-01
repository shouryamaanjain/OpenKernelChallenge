# p442: decode full sorted-mode prologue (attn_kernel, STAGES 3, page 1): (1) the chunk's raw page-table entries come by 4
# TMA bulk pieces (own barriers) and the histogram counts each piece as soon as it lands; (2) the histogram's atomicAdd
# returns each entry's rank inside its (warp, bucket) and packs it into bits 22..31 of the entry (page indices < 2^22,
# rank < 1023), so the scatter needs no atomics (pos = warp's bucket base + rank). A rank overflow (adversarial page
# tables only) falls back to the old two-pass atomic sort. usage: p442.py SRC DST MODNAME
import sys, re
src, dst, mod = sys.argv[1:4]
s = open(src).read()
m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
k0 = s.index("attn_kernel(Params p, int chunk) {")
k1 = s.index("// ---------------------------------------------------------------- q_len 8: FP8 wgmma kernel", k0)
body = s[k0:k1]
def rep(a, b, cnt=1):
    global body
    assert body.count(a) == cnt, (body.count(a), a[:140])
    body = body.replace(a, b)
# 1. bulk load in 4 pieces (piece barriers: +72 (existing), +24, +32, +40 after newkv; L == 1 only)
rep("""    if (tid == 0) {
      mbar_init(ptbar, 1);
      if (kb > 0) {
        mbar_arrive_expect_tx(ptbar, (uint32_t)(a1 - a0));
        bulk_g2s(smem_u32(reinterpret_cast<int*>(tiles)), reinterpret_cast<const void*>(a0), (uint32_t)(a1 - a0), ptbar);
      } else {
        asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(ptbar) : "memory");
      }
    }""", """    if (tid == 0) {
      #pragma unroll
      for (int pc = 0; pc < 4; pc++) {
        const uint32_t pb = pc == 0 ? ptbar : smem_u32(newkv + L * 256 + 16 + 8 * pc);
        const uintptr_t b0 = a0 + (((a1 - a0) >> 4) * pc / 4 << 4), b1 = pc == 3 ? a1 : a0 + (((a1 - a0) >> 4) * (pc + 1) / 4 << 4);
        mbar_init(pb, 1);
        if (b1 > b0) {
          mbar_arrive_expect_tx(pb, (uint32_t)(b1 - b0));
          bulk_g2s(smem_u32(reinterpret_cast<int*>(tiles)) + (uint32_t)(b0 - a0), reinterpret_cast<const void*>(b0), (uint32_t)(b1 - b0), pb);
        } else {
          asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];\\n" :: "r"(pb) : "memory");
        }
      }
    }""")
# 2. the barrier wait: only the tail copies here; the pieces are awaited inside the sort
rep("""  if (ptbulk) {
    __syncthreads();   // the barrier's init is visible to every thread
    mbar_wait(ptbar, 0);
  }
""", """  if (ptbulk) {
    __syncthreads();   // the barriers' inits are visible to every thread (the pieces are awaited in the sort)
  }
""")
# 3. the sort (STAGES == 3 && srt): piecewise histogram with packed ranks, atomic-free scatter, fallback
rep("""    const int ns = max(0, min(ntiles, vis / TILE)) * TILE, n = ntiles * TILE;
    for (int k = ns + tid; k < n; k += NTHR) sbuf[k] = raw[k];
    int* wh = hist + 256 * warp;""", """    const int ns = max(0, min(ntiles, vis / TILE)) * TILE, n = ntiles * TILE;
    int* wh = hist + 256 * warp;""")
old_hist = """    int* wh = hist + 256 * warp;
    for (int k = lane; k < 256; k += 32) wh[k] = 0;
    __syncwarp();
    const int bsh = p.bshift;
    #pragma unroll 4
    for (int k = warp * 32 + lane; k < ns; k += NTHR) atomicAdd(&wh[raw[k] >> bsh], 1);
    __syncthreads();"""
new_hist = """    int* wh = hist + 256 * warp;
    for (int k = lane; k < 256; k += 32) wh[k] = 0;
    __syncwarp();
    const int bsh = p.bshift;
    // packed ranks (page indices < 2^22): the histogram's atomicAdd returns the entry's rank in its (warp, bucket)
    const bool rk = ptbulk && bsh <= 14;
    int ovf = 0;
    if (rk) {
      // raw index k <-> address a + 4k; piece pc covers raw [pk[pc], pk[pc + 1])
      const uintptr_t a = reinterpret_cast<uintptr_t>(ptab + p0), a0 = a & ~(uintptr_t)15;
      const int nv = max(0, min(nraw, maxpos - p0));
      const uintptr_t a1 = reinterpret_cast<uintptr_t>(ptab + p0 + nv) & ~(uintptr_t)15;
      #pragma unroll 1
      for (int pc = 0; pc < 4; pc++) {
        const uint32_t pb = pc == 0 ? ptbar : smem_u32(newkv + L * 256 + 16 + 8 * pc);
        const uintptr_t b0 = a0 + (((a1 - a0) >> 4) * pc / 4 << 4), b1 = pc == 3 ? a1 : a0 + (((a1 - a0) >> 4) * (pc + 1) / 4 << 4);
        const int ks = max(0, (int)(((intptr_t)b0 - (intptr_t)a) >> 2)), ke = pc == 3 ? ns : min(ns, (int)(((intptr_t)b1 - (intptr_t)a) >> 2));
        mbar_wait(pb, 0);
        const int lo = warp * 32 + lane;
        int k = ks + ((lo - ks) % NTHR + NTHR) % NTHR;
        #pragma unroll 4
        for (; k < ke; k += NTHR) {
          const int e = raw[k];
          const int r = atomicAdd(&wh[e >> bsh], 1);
          ovf |= r >= 1023;
          raw[k] = e | (min(r, 1023) << 22);
        }
      }
    } else {
      if (ptbulk) {
        #pragma unroll 1
        for (int pc = 0; pc < 4; pc++) mbar_wait(pc == 0 ? ptbar : smem_u32(newkv + L * 256 + 16 + 8 * pc), 0);
      }
      #pragma unroll 4
      for (int k = warp * 32 + lane; k < ns; k += NTHR) atomicAdd(&wh[raw[k] >> bsh], 1);
    }
    const int any_ovf = __syncthreads_or(ovf);
    if (rk && any_ovf) {   // rank overflow (adversarial page tables): unpack and count again
      for (int k = lane; k < 256; k += 32) wh[k] = 0;
      for (int k = warp * 32 + lane; k < ns; k += NTHR) raw[k] &= 0x3fffff;
      __syncthreads();
      #pragma unroll 4
      for (int k = warp * 32 + lane; k < ns; k += NTHR) atomicAdd(&wh[raw[k] >> bsh], 1);
      __syncthreads();
    }
    const bool packed = rk && !any_ovf;
    for (int k = ns + tid; k < n; k += NTHR) sbuf[k] = raw[k];   // tail tiles keep their order (every piece has landed)"""
rep(old_hist, new_hist)
old_scat = """    __syncthreads();
    #pragma unroll 4
    for (int k = warp * 32 + lane; k < ns; k += NTHR) { const int e = raw[k]; sbuf[atomicAdd(&wh[e >> bsh], 1)] = e; }
    __syncthreads();
    for (int tl = 0; tl < 2 * STAGES - 1; tl++) fill_idx(tl);
    __syncthreads();   // entries in the ring; the raw entries (tile ring) are dead
  } else if (srt) {"""
new_scat = """    __syncthreads();
    if (packed) {   // atomic-free scatter: the warp's bucket base + the packed rank
      #pragma unroll 4
      for (int k = warp * 32 + lane; k < ns; k += NTHR) { const int v = raw[k], e = v & 0x3fffff; sbuf[wh[e >> bsh] + ((unsigned)v >> 22)] = e; }
    } else {
      #pragma unroll 4
      for (int k = warp * 32 + lane; k < ns; k += NTHR) { const int e = raw[k]; sbuf[atomicAdd(&wh[e >> bsh], 1)] = e; }
    }
    __syncthreads();
    for (int tl = 0; tl < 2 * STAGES - 1; tl++) fill_idx(tl);
    __syncthreads();   // entries in the ring; the raw entries (tile ring) are dead
  } else if (srt) {"""
rep(old_scat, new_scat)
s = s[:k0] + body + s[k1:]
open(dst, "w").write(s)
print("wrote", dst)
