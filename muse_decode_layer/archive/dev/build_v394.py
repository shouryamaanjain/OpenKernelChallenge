"""v394 = v391 + LFP (knob _LFP, lfin arg bit 1): lfin loads every post-wait-independent input before the PDL wait --
the CTA's second token's topk_ids (slot rows q1) and both tokens' topk weights (0 for remote slots, smem sw) -- so the
post-wait chain per token is the ybuf round trip + the sumsq reduction only (was: + an ids / tw round trip per token,
+ an ids round trip before token 2's ybuf loads at T 256).
usage: python dev/build_v394.py sub_v391.py sub_v394.py"""
import sys
SRC, OUT = sys.argv[1], sys.argv[2]
s = open(SRC).read()


def rep(src, old, new, cnt=1):
    assert src.count(old) == cnt, (old[:100], src.count(old))
    return src.replace(old, new)


s = rep(s, '''  __shared__ float rs[8];
  // v363 (ytok): each slot's ybuf row is token * 8 + slot; locality from topk_ids (written by moeprep, before the MoE)
  const int lo = ytok ? __ldg(lo_ptr) : 0;
  int q0[8];
  if (ytok) {
    const int tk0 = blockIdx.x;
#pragma unroll
    for (int s = 0; s < 8; ++s) { const int e = tk0 < M ? __ldg(ids + tk0 * 8 + s) - lo : -1; q0[s] = (e >= 0 && e < nloc) ? tk0 * 8 + s : -1; }
  }
''', '''  __shared__ float rs[8];
  __shared__ float sw[2][8];
  // v363 (ytok): each slot's ybuf row is token * 8 + slot; locality from topk_ids (written by moeprep, before the MoE)
  const bool lfp = ytok & 2;   // v394 (LFP): both tokens' slot rows and weights before the PDL wait (moeprep's outputs)
  ytok &= 1;
  const int lo = ytok ? __ldg(lo_ptr) : 0;
  int q0[8], q1[8];
  if (ytok) {
    const int tk0 = blockIdx.x, tk1 = tk0 + gridDim.x;
#pragma unroll
    for (int s = 0; s < 8; ++s) {
      const int e = tk0 < M ? __ldg(ids + tk0 * 8 + s) - lo : -1; q0[s] = (e >= 0 && e < nloc) ? tk0 * 8 + s : -1;
      const int e1 = (lfp && tk1 < M) ? __ldg(ids + tk1 * 8 + s) - lo : -1; q1[s] = (e1 >= 0 && e1 < nloc) ? tk1 * 8 + s : -1;
    }
    if (lfp && tid < 16) {
      const int tk = tid < 8 ? tk0 : tk1, e = tk < M ? __ldg(ids + tk * 8 + (tid & 7)) - lo : -1;
      sw[tid >> 3][tid & 7] = (e >= 0 && e < nloc) ? __ldg(tw + tk * 8 + (tid & 7)) : 0.f;
    }
    __syncthreads();
  }
''')
s = rep(s, '''  for (int tk = blockIdx.x; tk < M; tk += gridDim.x) {   // v361: ceil(M / grid) tokens per CTA (one wave up to 2 x nsm)
  int q[8];
  if (ytok && tk == (int)blockIdx.x) {
  #pragma unroll
    for (int s = 0; s < 8; ++s) q[s] = q0[s];
  } else if (ytok) {''', '''  for (int tk = blockIdx.x, it = 0; tk < M; tk += gridDim.x, ++it) {   // v361: ceil(M / grid) tokens per CTA
  int q[8];
  if (ytok && it == 0) {
  #pragma unroll
    for (int s = 0; s < 8; ++s) q[s] = q0[s];
  } else if (ytok && lfp && it == 1) {
  #pragma unroll
    for (int s = 0; s < 8; ++s) q[s] = q1[s];
  } else if (ytok) {''')
s = rep(s, '''    const int e_ = __ldg(ids + tk * 8 + tid) - lo;
    const bool loc_ = ytok ? (e_ >= 0 && e_ < nloc) : (__ldcg(posg + tk * 8 + tid) >= 0);
    rs[tid] = loc_ ? __ldg(tw + tk * 8 + tid) * rsqrtf(t * (1.f / HD) + 1e-8f) : 0.f;''',
        '''    if (ytok && lfp && it < 2) {
      rs[tid] = sw[it][tid] * rsqrtf(t * (1.f / HD) + 1e-8f);
    } else {
      const int e_ = __ldg(ids + tk * 8 + tid) - lo;
      const bool loc_ = ytok ? (e_ >= 0 && e_ < nloc) : (__ldcg(posg + tk * 8 + tid) >= 0);
      rs[tid] = loc_ ? __ldg(tw + tk * 8 + tid) * rsqrtf(t * (1.f / HD) + 1e-8f) : 0.f;
    }''')
s = rep(s, '''(const int*)ids.data_ptr(), (const int*)lo_t.data_ptr(), (int)nloc, (int)(ytok && g_okc_ytok));''',
        '''(const int*)ids.data_ptr(), (const int*)lo_t.data_ptr(), (int)nloc, (int)(((ytok & 1) && g_okc_ytok) ? (1 | (ytok & 2)) : 0));''')
s = rep(s, '''xs["cnt"], 1 if _YTOK else 0)''', '''xs["cnt"], (1 if _YTOK else 0) | (2 if _LFP else 0))''')
s = rep(s, '''_XMERGEF = int(os.environ.get("MUSE_XMERGEF", "1"))''', '''_LFP = int(os.environ.get("MUSE_LFP", "1"))   # v394: lfin pre-wait ids / weights for both tokens
_XMERGEF = int(os.environ.get("MUSE_XMERGEF", "1"))''')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print(OUT, len(s.encode()), "bytes")
