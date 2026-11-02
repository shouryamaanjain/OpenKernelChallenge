"""v401 = v397 + LFD (knob _LFD, lfin arg bit 2): lfin discards (discard.global.L2: invalidate WITHOUT write-back) the XMOE
ybuf rows it just read -- they are dead (XMOE rewrites them every call) and otherwise get written back while the next
GEMM (the T > 32 unpooler) streams its weights (~0.3 us per dirty MB, Oct 26 glue_test).
usage: python dev/build_v401.py sub_v397.py sub_v401.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


s = rep(s, '''  // v363 (ytok): each slot's ybuf row is token * 8 + slot; locality from topk_ids (written by moeprep, before the MoE)
  const int lo = ytok ? __ldg(lo_ptr) : 0;''', '''  // v363 (ytok): each slot's ybuf row is token * 8 + slot; locality from topk_ids (written by moeprep, before the MoE)
  const bool lfd = ytok & 4;   // v401 (LFD): drop the read ybuf lines from L2 without write-back
  ytok &= 1;
  const int lo = ytok ? __ldg(lo_ptr) : 0;''')
s = rep(s, '''    rs[tid] = loc_ ? __ldg(tw + tk * 8 + tid) * rsqrtf(t * (1.f / HD) + 1e-8f) : 0.f;
  }
  __syncthreads();
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};''', '''    rs[tid] = loc_ ? __ldg(tw + tk * 8 + tid) * rsqrtf(t * (1.f / HD) + 1e-8f) : 0.f;
  }
  __syncthreads();
  if (lfd && (tid & 3) == 0) {   // every thread's ybuf loads completed before the barrier above
  #pragma unroll
    for (int s = 0; s < 8; ++s)
      if (q[s] >= 0) asm volatile("discard.global.L2 [%0], 128;" :: "l"(ybuf + (size_t)q[s] * HD + tid * 8) : "memory");
  }
  float acc[8] = {0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f, 0.f};''')
s = rep(s, '''(const int*)ids.data_ptr(), (const int*)lo_t.data_ptr(), (int)nloc, (int)(ytok && g_okc_ytok));''',
        '''(const int*)ids.data_ptr(), (const int*)lo_t.data_ptr(), (int)nloc, (int)(((ytok & 1) && g_okc_ytok) ? (1 | (ytok & 4)) : 0));''')
s = rep(s, '''xs["cnt"], 1 if _YTOK else 0)''', '''xs["cnt"], (1 if _YTOK else 0) | (4 if _LFD else 0))''')
s = rep(s, '''_XMERGEF = int(os.environ.get("MUSE_XMERGEF", "1"))''', '''_LFD = int(os.environ.get("MUSE_LFD", "1"))   # v401: lfin discards the dead XMOE ybuf lines (no write-back)
_XMERGEF = int(os.environ.get("MUSE_XMERGEF", "1"))''')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
