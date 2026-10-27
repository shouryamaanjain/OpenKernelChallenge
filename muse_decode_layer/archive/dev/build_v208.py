"""v208 = base + early routing for the moe session's kernel (T >= 16 with the sibling MoE, one launch, no hybrid):
moeprep's routing warps publish ids / weights early -- each warp fences its token's writes and counts in; the last
one releases rflag = the moe kernel's generation (ctrl[C_GEN], read after moeprep's own PDL wait: earlier calls are
complete) + 1. The moe kernel polls rflag before its PDL wait (bounded: falls back to griddepcontrol.wait, so a
protocol fault can only cost time, never hang), so the ids load, counts, pair lists, the combine's topw copies and
warp0_schedule (with the EARLY2 slot-0 TMA) overlap the rest of moeprep; griddepcontrol.wait moves to the role split,
before every x / inter read. The pre-split L2 prefetch of x is skipped in this mode (moeprep just wrote x: L2-resident).
Knob _MOEER (env MUSE_MOEER, default 1). python build_v208.py base out tag"""
import re, sys

SRC, OUT, TAG = sys.argv[1:4]
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


# ---- main module: moeprep publishes the routing
rep("""        int* __restrict__ ids, float* __restrict__ wts, int T, const __nv_bfloat16* __restrict__ hdead, int clear) {
    __shared__ float sh[32];""", """        int* __restrict__ ids, float* __restrict__ wts, int T, const __nv_bfloat16* __restrict__ hdead, int clear,
        int* __restrict__ rflag, const unsigned* __restrict__ genp) {
    __shared__ float sh[32];""")
rep("""        if (pass == 1 && lane < 8) {
            ids[gw * 8 + lane] = e;
            wts[gw * 8 + lane] = __fdividef(sv, tot + 1e-15f);
        }
    }
}""", """        if (pass == 1 && lane < 8) {
            ids[gw * 8 + lane] = e;
            wts[gw * 8 + lane] = __fdividef(sv, tot + 1e-15f);
        }
        if (pass == 1 && rflag != nullptr) {   // layer: publish the routing early (the moe kernel polls rflag pre-wait)
            if (lane < 8) __threadfence();
            __syncwarp();
            if (lane == 0) {
                const int old = atomicAdd(rflag + 1, 1);
                if (old == T - 1) {   // the last token's warp: every warp fenced its ids / weights before counting in
                    __threadfence();
                    rflag[1] = 0;     // the count, for the next call
                    const unsigned g = *(volatile const unsigned*)genp;   // the moe kernel's generation (earlier calls done)
                    asm volatile("st.release.gpu.global.u32 [%0], %1;" :: "l"(rflag), "r"(g + 1u) : "memory");
                }
            }
        }
    }
}""")
rep("""             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear) {
    launch_pdl(moeprep_kernel,""", """             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear,
             torch::Tensor rflag, torch::Tensor genp) {
    launch_pdl(moeprep_kernel,""")
rep("""        hdead.numel() ? (const __nv_bfloat16*)hdead.data_ptr() : (const __nv_bfloat16*)nullptr, (int)clear);""",
    """        hdead.numel() ? (const __nv_bfloat16*)hdead.data_ptr() : (const __nv_bfloat16*)nullptr, (int)clear,
        rflag.numel() ? rflag.data_ptr<int>() : (int*)nullptr, genp.numel() ? (const unsigned*)genp.data_ptr() : (const unsigned*)nullptr);""")
rep("""             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear);""",
    """             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T, int64_t route, torch::Tensor hdead, int64_t clear,
             torch::Tensor rflag, torch::Tensor genp);""")

# ---- moe module: poll before the wait, wait at the role split
rep("  int dq1, dq1pc;            // layer: phase-1 pool mode (0 off, 1 DQ1, 2 DQ1A) and its units per CTA (moe v128)\n",
    "  int dq1, dq1pc;            // layer: phase-1 pool mode (0 off, 1 DQ1, 2 DQ1A) and its units per CTA (moe v128)\n"
    "  const int* rflag;          // layer: moeprep's early routing flag (generation + 1), nullptr = wait first\n")
rep("""  // layer: the routing ids, weights and token rows come from the previous kernel (moeprep)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");""", """  // layer: the routing ids, weights and token rows come from the previous kernel (moeprep). With p.rflag moeprep has
  // published ids / weights early (release rflag = generation + 1): the schedule is built before the PDL wait, which
  // moves to the role split (first x reads); a bounded poll falls back to the wait, so it can never hang
  if (p.rflag) {
    if (tid == 0) {
      int spins = 0;
      while (true) {
        int f;
        asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(f) : "l"(p.rflag) : "memory");
        if (f == (int)(gen + 1u)) break;
        if (++spins > 40000) { asm volatile("griddepcontrol.wait;" ::: "memory"); break; }
        __nanosleep(40);
      }
    }
    __syncthreads();
  } else {
    asm volatile("griddepcontrol.wait;" ::: "memory");
  }
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");""")
rep("    idv[u] = i < npairs ? __ldg(p.ids + i) : 0;\n", "    idv[u] = i < npairs ? __ldcg(p.ids + i) : 0;   // layer: written by moeprep during this kernel (L2 reads)\n")
rep("""    const size_t xbytes = (size_t)p.M * HD * 2, per = (xbytes / gridDim.x + 127) & ~(size_t)127;
    const char* xb = reinterpret_cast<const char*>(p.x);
    for (size_t o = (size_t)blockIdx.x * per + (size_t)(tid - 32) * 128; o < min(xbytes, (size_t)(blockIdx.x + 1) * per);
         o += (size_t)(NTHREADS - 32) * 128)
      prefetch_l2(xb + o);""", """    const size_t xbytes = (size_t)p.M * HD * 2, per = (xbytes / gridDim.x + 127) & ~(size_t)127;
    const char* xb = reinterpret_cast<const char*>(p.x);
    if (!p.rflag)   // layer: early routing runs this before moeprep has written x (which then sits in L2 anyway)
    for (size_t o = (size_t)blockIdx.x * per + (size_t)(tid - 32) * 128; o < min(xbytes, (size_t)(blockIdx.x + 1) * per);
         o += (size_t)(NTHREADS - 32) * 128)
      prefetch_l2(xb + o);""")
anchor = """  if (warp == 0) warp0_schedule(p, S, descs, ring_s, bars_s, lane);
  __syncthreads();
  if (tid == 0) {
    TRACE(1);
  }
  if (warp >= NCW) {
    // the support warpgroup (producer, reducer, loader, helper) hands registers to the consumer warpgroups"""
rep(anchor, anchor.replace("""  __syncthreads();
  if (tid == 0) {""", """  __syncthreads();
  if (p.rflag) asm volatile("griddepcontrol.wait;" ::: "memory");   // layer: early routing -- x / inter from here on
  if (tid == 0) {"""))
# moe_forward: the flag tensor (single launch only: consecutive launches have their own generations)
n = s.count("                 int64_t amax, torch::Tensor addend) {\n  Params p;\n")
assert n == 1, n
s = s.replace("                 int64_t amax, torch::Tensor addend) {\n  Params p;\n",
              "                 int64_t amax, torch::Tensor addend, torch::Tensor rflag) {\n  Params p;\n"
              "  p.rflag = (rflag.numel() && x.size(0) <= MAXM) ? rflag.data_ptr<int>() : nullptr;\n")
n = s.count("                 int64_t amax, torch::Tensor addend);\n")
assert n == 1, n
s = s.replace("                 int64_t amax, torch::Tensor addend);\n", "                 int64_t amax, torch::Tensor addend, torch::Tensor rflag);\n")

# ---- python: flag buffer, knob, call sites
rep("""    st["mctrl"] = torch.zeros((1024,), dtype=torch.int32, device=dev)
""", """    st["mctrl"] = torch.zeros((1024,), dtype=torch.int32, device=dev)
    st["mrflag"] = torch.zeros((4,), dtype=torch.int32, device=dev)   # early routing: [flag, count]
""")
rep("""_RTAB = [0]
""", """_RTAB = [0]
_MOEER = int(os.environ.get("MUSE_MOEER", "1"))   # early routing: moeprep publishes ids / weights, the moe kernel builds its schedule pre-wait
_MOE_CGEN = 512   # the moe kernel's ctrl[C_GEN] (CSET0 + 2 * CSET without LPOOL)
""")
rep("""        elif True:
          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 1)""",
    """        elif True:
          _er = bool(_MOEER and not (_MOE8 and T <= _MOE8_MAXT) and not (_MOEH > 0 and T >= _MOEH_T))
          _rf = (st["mrflag"], st["mctrl"][_MOE_CGEN:_MOE_CGEN + 1]) if _er else (_NOZERO[0], _NOZERO[0])
          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 1, *_rf)""")
rep("""                               logits, st["router_bias"], 0, st["mss"], *wm_args, _MOEH if hy else 0, moeA if hy else _NOZERO[0])
    elif T <= GEMV_MAX_T:""", """                               logits, st["router_bias"], 0, st["mss"], *wm_args, _MOEH if hy else 0, moeA if hy else _NOZERO[0], _rf[0])
    elif T <= GEMV_MAX_T:""")
rep("""        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 0, h, 1)""",
    """        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 0, h, 1, _NOZERO[0], _NOZERO[0])""")
rep("""                               logits, st["router_bias"], 1, st["mss"], *wm_args, 0, _NOZERO[0])""",
    """                               logits, st["router_bias"], 1, st["mss"], *wm_args, 0, _NOZERO[0], _NOZERO[0])""")
rep("""        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 0)""",
    """        _er = bool(_MOEER and not (_MOEH > 0 and T <= 256) and T <= 512)
        _rf = (st["mrflag"], st["mctrl"][_MOE_CGEN:_MOE_CGEN + 1]) if _er else (_NOZERO[0], _NOZERO[0])
        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 0, *_rf)""")
rep("""                               pr, st["router_bias"], 0, st["mss"], *wm_args, _MOEH if hy else 0, moeA if hy else _NOZERO[0])""",
    """                               pr, st["router_bias"], 0, st["mss"], *wm_args, _MOEH if hy else 0, moeA if hy else _NOZERO[0], _rf[0])""")
assert "ext.moeprep(" in s and s.count("ext.moeprep(") == 3
s = re.sub(r'"muse_layer_v\d+[a-z]*(_attn|_moe|_uk|_m8)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
