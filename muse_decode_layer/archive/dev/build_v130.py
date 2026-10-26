"""v130 = v128 + muse_moe_w4a16 v86's control protocol and DQ_GRAB (their lab34: v86 vs v81 +0.5%, d1 +2.1%; v81's
DQ_GRAB 1 for M = 1: d1 -2%): two control-counter sets alternating by call (generation counter = CTA exits so far,
read at kernel start; the last CTA clears the other set for the next call), relaxed red.add at exit instead of
__threadfence + last-CTA clean-up; pool units claimed one at a time when M = 1. ctrl grows to 1024 ints. The rik-only
distributed-combine scratch (p.ss) is disabled (rik is unused: _RIKMAX = 0)."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v128.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v130.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v130"
src = open(SRC).read()
OLDTAG = re.search(r'"muse_layer_(v\d+)_moe"', src).group(1)


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:120])
    return s.replace(old, new)


src = rep(src, "constexpr int DQ_GRAB = 2;                   // pool units claimed per atomic",
          "#define DQ_GRAB p.dqgrab                     // pool units claimed per atomic (1 for M = 1: finer tail balance)")
src = rep(src, "constexpr int C_EXIT = 1, C_XPREP = 2, C_DQ = 4, C_CNT1 = 64, C_CNT2 = 96;",
          "constexpr int C_XPREP = 2, C_DQ = 4, C_CNT1 = 64, C_CNT2 = 96;\n"
          "constexpr int CSET0 = 256, CSET = 128, C_GEN = CSET0 + 2 * CSET;  // ctrl: [unused 0, 256) [set 0] [set 1] [generation]")
# Sched: cbase; Params: dqgrab (both structs have an `int ke;` line: insert after each one in its struct)
KE = "  int ke;                    // wf: A units ahead of the W units in phase 0\n"
assert src.count(KE) == 2
i_s = src.index("struct Sched {")
i_p = src.index("struct Params {", i_s)   # the moe module's (other modules have their own Params)
k_s = src.index(KE, i_s)
k_p = src.index(KE, i_p)
assert i_s < k_s < i_p < k_p, (i_s, k_s, i_p, k_p)
ins = sorted([(k_s + len(KE), "  int cbase;                 // this call's control counters: ctrl[cbase + C_*] (two sets, alternating by call)\n"),
              (k_p + len(KE), "  int dqgrab;                // dynamic pool: A units claimed per atomic\n")], reverse=True)
for pos, txt in ins:
    src = src[:pos] + txt + src[pos:]
# every counter address goes through this call's set
n0 = src.count("p.ctrl + C_")
src = re.sub(r"p\.ctrl \+ C_(DQ|XPREP|CNT1|CNT2)", r"p.ctrl + S.cbase + C_\1", src)
src = rep(src, "atomicAdd(p.ctrl + (d.kind == 1 ? C_CNT1 : C_CNT2) + d.e, 1);", "atomicAdd(p.ctrl + S.cbase + (d.kind == 1 ? C_CNT1 : C_CNT2) + d.e, 1);")
print("counter refs rewritten:", n0)
# start: generation, this call's set, clear the other set
src = rep(src, """  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) { TRACE(0); TRACEV(124, clock64()); }

  if (tid == 0) {
    for (int s = 0; s < NSLOT; s++) {""", """  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
  if (tid == 0) { TRACE(0); TRACEV(124, clock64()); }
  // control counters: two sets alternating by call (generation = CTA exits so far / grid); the previous call (complete:
  // stream order) used the other set, which this call clears for the next one -- no fence or last-CTA clean-up at exit
  const unsigned gen = tid == 0 ? (unsigned)ld_relaxed(p.ctrl + C_GEN) : 0u;

  if (tid == 0) {
    for (int s = 0; s < NSLOT; s++) {""")
src = rep(src, "  if (tid == 0) { S.rr = p.rr; S.wf = p.wf; S.ach = p.ach; S.ke = p.ke; S.wtr = 0; }",
          "  if (tid == 0) { S.rr = p.rr; S.wf = p.wf; S.ach = p.ach; S.ke = p.ke; S.wtr = 0; S.cbase = CSET0 + CSET * (int)(gen / gridDim.x & 1u); }")
src = rep(src, """  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __syncthreads();
  for (int b = warp * 32; b < npairs; b += NTHREADS) {""", """  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __syncthreads();
  if (blockIdx.x == gridDim.x - 1 && tid < CSET) p.ctrl[CSET0 + CSET - (S.cbase - CSET0) + tid] = 0;
  for (int b = warp * 32; b < npairs; b += NTHREADS) {""")
src = rep(src, """    __threadfence();
    if (atomicAdd(p.ctrl + C_EXIT, 1) == (int)gridDim.x - 1) {
      // every CTA is past its last use of the counters: clear them for the next call
      for (int e = 0; e < NEXP; e++) { p.ctrl[C_CNT1 + e] = 0; p.ctrl[C_CNT2 + e] = 0; }
      p.ctrl[C_XPREP] = 0;
      if (p.ss) for (int i = 0; i < p.M * TOPK; i++) p.ss[i] = 0.f;
      p.ctrl[C_DQ] = 0;
      p.ctrl[C_DQ + 1] = 0;
      p.ctrl[C_EXIT] = 0;
    }""", """    asm volatile("red.relaxed.gpu.global.add.u32 [%0], 1;" ::"l"(p.ctrl + C_GEN) : "memory");""")
src = rep(src, "  p.ss = (rik && x.size(0) <= 4 && ss.numel() > 0) ? ss.data_ptr<float>() : nullptr;  // distributed combine: M <= 4",
          "  p.ss = nullptr;   // distributed combine (rik only) off: its scratch had a last-CTA clean-up")
src = rep(src, "  p.rr = (int)rr;\n", "  p.rr = (int)rr;\n  p.dqgrab = p.M == 1 ? 1 : 2;\n", 1)
src = rep(src, '    st["mctrl"] = torch.zeros((128,), dtype=torch.int32, device=dev)', '    st["mctrl"] = torch.zeros((1024,), dtype=torch.int32, device=dev)')
src = re.sub(r'"muse_layer_%s(_attn|_moe|_pj)?"' % OLDTAG, lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
assert not re.search(r"p\.ctrl \+ \(", src) and src.count("p.ctrl + C_GEN") == 2, "a counter reference outside the call's set"
open(OUT, "w").write(src)
print("wrote", OUT)
