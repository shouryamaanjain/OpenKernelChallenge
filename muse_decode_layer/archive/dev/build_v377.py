"""v377 = v376 + LFPRE: lfin (YTOK path) loads, BEFORE its PDL wait, everything moeprep wrote for its first two tokens:
the second token's slot locality (q1, from topk_ids) and both tokens' top-k weights / locality flags for the rs[] threads
(tid < 8). moeprep finished before XMOE's own wait, which precedes the trigger that launches lfin, so these reads are
ordered. Removes the post-wait topk_weights round trip (after the first __syncthreads) from every token's chain and the
ids round trip from the second token's.
usage: python3 dev/build_v377.py sub_v376.py sub_v377.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()


def rp(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


rp("""  int q0[8];
  if (ytok) {
    const int tk0 = blockIdx.x;
#pragma unroll
    for (int s = 0; s < 8; ++s) { const int e = tk0 < M ? __ldg(ids + tk0 * 8 + s) - lo : -1; q0[s] = (e >= 0 && e < nloc) ? tk0 * 8 + s : -1; }
  }""", """  int q0[8], q1[8];
  float rw0 = 0.f, rw1 = 0.f;   // v377: tid < 8: slot tid's weight (0 if not local) of the first / second token
  if (ytok) {
    const int tk0 = blockIdx.x, tk1 = blockIdx.x + gridDim.x;
#pragma unroll
    for (int s = 0; s < 8; ++s) { const int e = tk0 < M ? __ldg(ids + tk0 * 8 + s) - lo : -1; q0[s] = (e >= 0 && e < nloc) ? tk0 * 8 + s : -1; }
#pragma unroll
    for (int s = 0; s < 8; ++s) { const int e = tk1 < M ? __ldg(ids + tk1 * 8 + s) - lo : -1; q1[s] = (e >= 0 && e < nloc) ? tk1 * 8 + s : -1; }
    if (tid < 8) {
      rw0 = (tk0 < M && q0[tid] >= 0) ? __ldg(tw + tk0 * 8 + tid) : 0.f;
      rw1 = (tk1 < M && q1[tid] >= 0) ? __ldg(tw + tk1 * 8 + tid) : 0.f;
    }
  }""")
rp("""  int q[8];
  if (ytok && tk == (int)blockIdx.x) {
  #pragma unroll
    for (int s = 0; s < 8; ++s) q[s] = q0[s];
  } else if (ytok) {""", """  int q[8];
  const int kk = (tk - (int)blockIdx.x) / (int)gridDim.x;   // v377: 0 / 1 = the preloaded tokens
  if (ytok && kk == 0) {
  #pragma unroll
    for (int s = 0; s < 8; ++s) q[s] = q0[s];
  } else if (ytok && kk == 1) {
  #pragma unroll
    for (int s = 0; s < 8; ++s) q[s] = q1[s];
  } else if (ytok) {""")
rp("""    const int e_ = __ldg(ids + tk * 8 + tid) - lo;
    const bool loc_ = ytok ? (e_ >= 0 && e_ < nloc) : (__ldcg(posg + tk * 8 + tid) >= 0);
    rs[tid] = loc_ ? __ldg(tw + tk * 8 + tid) * rsqrtf(t * (1.f / HD) + 1e-8f) : 0.f;""",
   """    if (ytok && kk < 2) {   // v377: weight (0 for a non-local slot) preloaded before the PDL wait
      rs[tid] = (kk == 0 ? rw0 : rw1) * rsqrtf(t * (1.f / HD) + 1e-8f);
    } else {
    const int e_ = __ldg(ids + tk * 8 + tid) - lo;
    const bool loc_ = ytok ? (e_ >= 0 && e_ < nloc) : (__ldcg(posg + tk * 8 + tid) >= 0);
    rs[tid] = loc_ ? __ldg(tw + tk * 8 + tid) * rsqrtf(t * (1.f / HD) + 1e-8f) : 0.f;
    }""")
open(out, "w").write(s)
print("wrote", out, len(s))
