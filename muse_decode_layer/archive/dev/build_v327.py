"""v327 = v326 + LFWARM: the XMOE combine kernel (okc::lfin_kernel) runs its body once DRY before griddepcontrol.wait
(the CTAs land on SMs freed by early-finishing XMOE CTAs and would otherwise idle through the XMOE tail), so the
post-wait pass runs from warm instruction lines (the judge's L2 flush makes every kernel's code cold; the moe session's
FWARM measured ~-1% on W shapes for the same effect in their final pass). One copy of the body (#pragma unroll 1 over
pass 0 = dry, pass 1 = real): the dry pass reads row 0 of each route's ybuf slot range (valid memory, stale data,
results discarded) and skips the zeroing and the store. Only CTAs of the first wave (blockIdx.x < OKC_LFWARM_MAXB) warm.
Knob _X_LFWARM (MUSE_LFWARM, default 1) -> -DOKC_LFWARM.
usage: python dev/build_v327.py   (reads sub_v326.py, writes sub_v327.py)"""
SRC, OUT = "sub_v326.py", "sub_v327.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


old_body_start = """  float w[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) w[s] = __ldg(tw + tk * 8 + s);
  asm volatile("griddepcontrol.wait;\\n" ::: "memory");
  if (tk == 0) {
    for (int i = tid; i < jmax; i += 512) { doneA[i] = 0; xready[i] = 0; }
    for (int i = tid; i < jmax * 16; i += 512) doneAs[i] = 0;
    if (tid < 2) ctr[tid] = 0;
  }
  int q[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) q[s] = __ldcg(posg + tk * 8 + s);
"""
new_body_start = """  float w[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) w[s] = __ldg(tw + tk * 8 + s);
#if OKC_LFWARM
  const int pass0 = tk < OKC_LFWARM_MAXB ? 0 : 1;
#else
  const int pass0 = 1;
#endif
  #pragma unroll 1
  for (int pass = pass0; pass < 2; ++pass) {
  if (pass) asm volatile("griddepcontrol.wait;\\n" ::: "memory");
  if (pass && tk == 0) {
    for (int i = tid; i < jmax; i += 512) { doneA[i] = 0; xready[i] = 0; }
    for (int i = tid; i < jmax * 16; i += 512) doneAs[i] = 0;
    if (tid < 2) ctr[tid] = 0;
  }
  int q[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) q[s] = pass ? __ldcg(posg + tk * 8 + s) : 0;
"""
rep(old_body_start, new_body_start)
old_end = """  *reinterpret_cast<uint4*>(out + (size_t)tk * HD + tid * 8) = o;
}
}  // namespace okc
void okc_fin("""
new_end = """  if (pass) *reinterpret_cast<uint4*>(out + (size_t)tk * HD + tid * 8) = o;
  __syncthreads();   // the dry pass's red / rs reads finish before the real pass rewrites them
  }
}
}  // namespace okc
void okc_fin("""
rep(old_end, new_end)
# compile-time knob (defines live in _X_MAIN_DEFINES / call-time sfx; add a default)
rep("_X_CUDA_SRC = r\'\'\'\n#include <cuda_bf16.h>\n",
    "_X_CUDA_SRC = r\'\'\'\n#ifndef OKC_LFWARM\n#define OKC_LFWARM 1\n#endif\n#ifndef OKC_LFWARM_MAXB\n#define OKC_LFWARM_MAXB 132\n#endif\n#include <cuda_bf16.h>\n")

# the XMOE kernel releases lfin right after its own PDL wait (moeprep's outputs are complete; the grid is persistent,
# one CTA per SM, all resident) so lfin CTAs land on SMs as XMOE CTAs exit and warm during the XMOE tail
rep("""DBG(0);
asm volatile("griddepcontrol.wait;\\n" ::: "memory");
#if OKC_WS
if (tid >= NT) { ws_helper(""", """DBG(0);
asm volatile("griddepcontrol.wait;\\n" ::: "memory");
#if OKC_LFWARM
if (p.lfin) asm volatile("griddepcontrol.launch_dependents;\\n" ::: "memory");
#endif
#if OKC_WS
if (tid >= NT) { ws_helper(""")

# run-time knob for A/B probes: _X_LFWARM 0 selects the XMOE module built with -DOKC_LFWARM=0 (v326 behaviour)
rep('_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))',
    '_X_LFWARM = int(os.environ.get("MUSE_LFWARM", "1"))   # v327: lfin dry pass + XMOE early trigger (0: v326)\n_XLFIN = int(os.environ.get("MUSE_XLFIN", "1"))')
rep("""    xe = _X__ext(tuple(_X__main_defines(xs["sfx"])) + xs["sfx"])""",
    """    xsf = xs["sfx"] + (("-DOKC_LFWARM=0",) if (not _X_LFWARM and xs["sfx"]) else ())   # v327
    xe = _X__ext(tuple(_X__main_defines(xsf)) + xsf)""")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
