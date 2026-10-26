"""v131 = v130 + muse_moe_w4a16 v94's start-up fix (their H200 lab: -1.2% geo vs v86, d1 -2.6%, d16 -1.6%, v1 -1.4%,
bitwise-identical output): consumer warps 1-7 build the per-expert pair lists (build_pairs7: offsets from their own
exclusive prefix of S.cnt, 7-warp segments, named barrier 5) while warp 0 runs build_order, instead of all consumers
after the role split; the combine's routing weights (ctopw) are cp.async'ed with the epilogue constants."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v130.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v131.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v131"
src = open(SRC).read()
OLDTAG = re.search(r'"muse_layer_(v\d+)_moe"', src).group(1)


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:120])
    return s.replace(old, new)


BP7 = r'''
// Consumer warps 1-7 build the per-expert pair lists while warp 0 builds the schedule (it was on the consumers' start-up
// path, ~1.3 us of cold code). Same order as one list per expert in pair order; offsets from the counts directly.
__device__ void build_pairs7(Sched& S, const Params& p, int warp, int lane) {
  const int npairs = p.M * TOPK, wi = warp - 1;
  const int seg = ((npairs + NCW - 2) / (NCW - 1) + 31) / 32 * 32;
  const int beg = wi * seg, end = min(npairs, beg + seg);
  int off = S.cnt[lane];
#pragma unroll
  for (int d = 1; d < 32; d <<= 1) {
    const int t = __shfl_up_sync(FULL, off, d);
    if (lane >= d) off += t;
  }
  off -= S.cnt[lane];  // exclusive prefix: this expert's first pair slot
  S.wcnt[wi][lane] = 0;
  __syncwarp();
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    const int e = i < end ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP && lane == __ffs(m) - 1) S.wcnt[wi][e] += __popc(m);
    __syncwarp();
  }
  asm volatile("bar.sync 5, %0;" ::"n"((NCW - 1) * 32) : "memory");
  {
    int base = off;
    for (int w = 0; w < wi; w++) base += S.wcnt[w][lane];
    S.wpos[wi][lane] = base;
  }
  __syncwarp();
  for (int b = beg; b < end; b += 32) {
    const int i = b + lane;
    const int e = i < end ? S.eid[i] : NEXP;
    const unsigned m = __match_any_sync(FULL, e);
    if (e < NEXP) {
      const int rank = __popc(m & ((1u << lane) - 1));
      S.pairs[S.wpos[wi][e] + rank] = (unsigned short)i;
    }
    __syncwarp();
    if (e < NEXP && lane == __ffs(m) - 1) S.wpos[wi][e] += __popc(m);
    __syncwarp();
  }
}
'''
anchor = "\n__device__ __forceinline__ int ld_acquire_cta_c(const int* p) {"
assert src.count(anchor) == 1
src = src.replace(anchor, BP7 + anchor)
src = rep(src, """      if (tid - 32 < NEXP) {
        cp_async4(smem_u32(S.gs1 + tid - 32), p.gs1 + tid - 32);
        cp_async4(smem_u32(S.gs2 + tid - 32), p.gs2 + tid - 32);
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    const size_t xbytes = (size_t)p.M * HD * 2, per = (xbytes / gridDim.x + 127) & ~(size_t)127;
    const char* xb = reinterpret_cast<const char*>(p.x);
    for (size_t o = (size_t)blockIdx.x * per + (size_t)(tid - 32) * 128; o < min(xbytes, (size_t)(blockIdx.x + 1) * per);
         o += (size_t)(NTHREADS - 32) * 128)
      prefetch_l2(xb + o);
  }""", """      if (tid - 32 < NEXP) {
        cp_async4(smem_u32(S.gs1 + tid - 32), p.gs1 + tid - 32);
        cp_async4(smem_u32(S.gs2 + tid - 32), p.gs2 + tid - 32);
      }
      if (!p.rik) {   // the combine's routing weights of this CTA's first 8 tokens (t = b, b + G, ...), async as well
        for (int i = tid - 32; i < 8 * TOPK; i += NCW * 32 - 32) {
          const int t = blockIdx.x + (i / TOPK) * gridDim.x;
          if (t < p.M) cp_async4(smem_u32(S.ctopw + i), p.topw + t * TOPK + i % TOPK);
        }
      }
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    const size_t xbytes = (size_t)p.M * HD * 2, per = (xbytes / gridDim.x + 127) & ~(size_t)127;
    const char* xb = reinterpret_cast<const char*>(p.x);
    for (size_t o = (size_t)blockIdx.x * per + (size_t)(tid - 32) * 128; o < min(xbytes, (size_t)(blockIdx.x + 1) * per);
         o += (size_t)(NTHREADS - 32) * 128)
      prefetch_l2(xb + o);
    if (warp < NCW) build_pairs7(S, p, warp, lane);   // while warp 0 builds the schedule
  }""")
src = rep(src, """    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\\n" ::"n"(REG_CONSUMER));
    build_pairs(S, p, warp, lane);
    if (p.rik) {
      asm volatile("griddepcontrol.wait;" ::: "memory");  // pn comes from the previous kernel
      if (tid == 0) TRACE(8);
    } else {
      for (int i = threadIdx.x; i < 8 * TOPK; i += NCW * 32) {  // preload: the combine runs from a cold L2
        const int t = blockIdx.x + (i / TOPK) * gridDim.x;
        if (t < p.M) S.ctopw[i] = __ldg(p.topw + t * TOPK + i % TOPK);
      }
    }""", """    asm volatile("setmaxnreg.inc.sync.aligned.u32 %0;\\n" ::"n"(REG_CONSUMER));
    if (p.rik) {
      asm volatile("griddepcontrol.wait;" ::: "memory");  // pn comes from the previous kernel
      if (tid == 0) TRACE(8);
    }""")
src = re.sub(r'"muse_layer_%s(_attn|_moe|_pj)?"' % OLDTAG, lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
