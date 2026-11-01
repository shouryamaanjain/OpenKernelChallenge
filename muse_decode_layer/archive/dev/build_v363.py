"""v363 = v362 + YTOK: in lfin mode XMOE's phase-B epilogue writes ybuf token-major (row = token * 8 + slot, from its own
entry table S.ent) and lfin derives each slot's row and locality from topk_ids / local_start itself (pre-wait for its
first token), so lfin no longer waits for the posg load before the ybuf loads (one dependent L2 round trip less per
token). Knob _YTOK (1 = on; host setter okc_set_ytok, so a probe can switch it).
usage: python3 dev/build_v363.py sub_v362.py sub_v363.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()


def rp(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


# XMOE params + epilogue
rp("int* posg;\nint lfin;\n", "int* posg;\nint lfin;\nint ytok;\n")
rp("""st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);""",
   """const size_t yr = p.ytok ? (size_t)S.ent[jst + tk] : (size_t)(jst + tk);   // v363: token-major rows for lfin
st_keep_f32(p.ybuf + (yr * HD + n0), d4[h] * w0);
st_keep_f32(p.ybuf + (yr * HD + n0 + 8), d4[2 + h] * w1);""")
rp("static int g_okc_pdl = 0;\n", "static int g_okc_pdl = 0;\nstatic int g_okc_ytok = 0;\nvoid okc_set_ytok(int64_t on) { g_okc_ytok = (on && OKC_WGS) ? 1 : 0; }   // v363: WGS epilogue only\n")
rp("p.posg = scratch.size() > 4 ? (int*)scratch[4].data_ptr() : nullptr; p.lfin = p.posg != nullptr;",
   "p.posg = scratch.size() > 4 ? (int*)scratch[4].data_ptr() : nullptr; p.lfin = p.posg != nullptr; p.ytok = p.lfin && g_okc_ytok;")
# lfin kernel
rp("""    int* __restrict__ xready, int* __restrict__ doneAs, int jmax, int M) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[16][8];
  __shared__ float rs[8];
""", """    int* __restrict__ xready, int* __restrict__ doneAs, int jmax, int M, const int* __restrict__ ids,
    const int* __restrict__ lo_ptr, int nloc, int ytok) {
  const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
  __shared__ float red[16][8];
  __shared__ float rs[8];
  // v363 (ytok): each slot's ybuf row is token * 8 + slot; locality from topk_ids (written by moeprep, before the MoE)
  const int lo = ytok ? __ldg(lo_ptr) : 0;
  int q0[8];
  if (ytok) {
    const int tk0 = blockIdx.x;
#pragma unroll
    for (int s = 0; s < 8; ++s) { const int e = tk0 < M ? __ldg(ids + tk0 * 8 + s) - lo : -1; q0[s] = (e >= 0 && e < nloc) ? tk0 * 8 + s : -1; }
  }
""")
rp("""  int q[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) q[s] = __ldcg(posg + tk * 8 + s);
""", """  int q[8];
  if (ytok && tk == (int)blockIdx.x) {
  #pragma unroll
    for (int s = 0; s < 8; ++s) q[s] = q0[s];
  } else if (ytok) {
  #pragma unroll
    for (int s = 0; s < 8; ++s) { const int e = __ldg(ids + tk * 8 + s) - lo; q[s] = (e >= 0 && e < nloc) ? tk * 8 + s : -1; }
  } else {
  #pragma unroll
    for (int s = 0; s < 8; ++s) q[s] = __ldcg(posg + tk * 8 + s);
  }
""")
rp("""    rs[tid] = __ldcg(posg + tk * 8 + tid) >= 0 ? __ldg(tw + tk * 8 + tid) * rsqrtf(t * (1.f / HD) + 1e-8f) : 0.f;""",
   """    const int e_ = __ldg(ids + tk * 8 + tid) - lo;
    const bool loc_ = ytok ? (e_ >= 0 && e_ < nloc) : (__ldcg(posg + tk * 8 + tid) >= 0);
    rs[tid] = loc_ ? __ldg(tw + tk * 8 + tid) * rsqrtf(t * (1.f / HD) + 1e-8f) : 0.f;""")
rp("void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M, int64_t lfk) {",
   "void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M, int64_t lfk, torch::Tensor ids,\n"
   "             torch::Tensor lo_t, int64_t nloc, int64_t ytok) {")
rp("""                     (__nv_bfloat16*)out.data_ptr(), ib, ib + 8, ib + 8 + 512, doneAs, (int)okc::JMAX, (int)M);""",
   """                     (__nv_bfloat16*)out.data_ptr(), ib, ib + 8, ib + 8 + 512, doneAs, (int)okc::JMAX, (int)M,
                     (const int*)ids.data_ptr(), (const int*)lo_t.data_ptr(), (int)nloc, (int)(ytok && g_okc_ytok));""")
rp("void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M, int64_t lfk);",
   "void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M, int64_t lfk, torch::Tensor ids,\n"
   "             torch::Tensor lo_t, int64_t nloc, int64_t ytok);\nvoid okc_set_ytok(int64_t on);")
rp('functions=["okc_run", "okc_set_pdl", "okc_fin"],', 'functions=["okc_run", "okc_set_pdl", "okc_fin", "okc_set_ytok"],')
# python
rp("""    xe.okc_set_pdl(1 if _X_PDL else 0)   # (host-side launch mode, read at each launch: a variant can switch it)
    scr = xs["scratch"] + [xs["dbg0"], xs["posg"]] if _XLFIN else xs["scratch"]   # v300: 5 tensors = LFIN on""",
   """    xe.okc_set_pdl(1 if _X_PDL else 0)   # (host-side launch mode, read at each launch: a variant can switch it)
    xe.okc_set_ytok(1 if (_YTOK and _XLFIN) else 0)   # v363: token-major ybuf for lfin
    scr = xs["scratch"] + [xs["dbg0"], xs["posg"]] if _XLFIN else xs["scratch"]   # v300: 5 tensors = LFIN on""")
rp("            xe.okc_fin(scr, wts[m0:m1], moe[m0:m1], m1 - m0, _LFK)",
   "            xe.okc_fin(scr, wts[m0:m1], moe[m0:m1], m1 - m0, _LFK, ids[m0:m1], data[\"local_start\"], xs[\"cnt\"], 1 if _YTOK else 0)")
rp('_LFK = int(os.environ.get("MUSE_LFK", "1"))   # v361: lfin loops over ceil(M / nsm) tokens per CTA (one wave at T 256)\n',
   '_LFK = int(os.environ.get("MUSE_LFK", "1"))   # v361: lfin loops over ceil(M / nsm) tokens per CTA (one wave at T 256)\n'
   '_YTOK = int(os.environ.get("MUSE_YTOK", "1"))   # v363: token-major ybuf, lfin rows from topk_ids (no posg round trip)\n')
open(out, "w").write(s)
print("wrote", out, len(s))
