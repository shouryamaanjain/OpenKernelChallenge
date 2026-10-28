"""v251 = v250 + two start-up / combine latency knobs (fork B):
- _M8IDF (grid bit 43 -> p.idf; needs _M8ETMA): warp 0's routing-id loads go out right after the PDL wait, BEFORE the
  early token rows (a load's response queues behind the SM's earlier loads: at T = 8 the 64 KB of early rows made the
  table build ~0.4 us slower on the H100 stamps).
- _M8LTRIG (grid bit 42 -> p.ltrig, moe8c flags bit 0): moe8 releases its dependents right after its own PDL wait
  instead of at entry, so moeprep (moe8's predecessor) has completed whenever moe8c starts; moe8c then loads the
  routing ids / weights before its PDL wait and only the local routes' z slices after it (one L2 round trip instead
  of two on the T = 8 combine's critical path). moe8c's CTAs only start near moe8's end anyway (registers).
usage: python build_v251.py src.py out.py"""
import re, sys

SRC, OUT = sys.argv[1:3]
s = open(SRC).read()


def rep(old, new, count=1):
    global s
    n = s.count(old)
    assert n == count, (old[:90], n)
    s = s.replace(old, new)


rep("  int etma;   // grid bit 41: T <= 8 early token rows + first stages issued by the table warp (v250)\n};",
    "  int etma;   // grid bit 41: T <= 8 early token rows + first stages issued by the table warp (v250)\n"
    "  int ltrig;  // grid bit 42: release the dependents after the PDL wait (moeprep complete when moe8c starts) (v251)\n"
    "  int idf;    // grid bit 43: with etma, warp 0's id loads before the early token rows (v251)\n};")
rep("  p.etma = (int)((grid >> 41) & 0x1);     // grid bit 41: early token rows + first stages (v250)\n",
    "  p.etma = (int)((grid >> 41) & 0x1);     // grid bit 41: early token rows + first stages (v250)\n"
    "  p.ltrig = (int)((grid >> 42) & 0x1);    // grid bit 42: late dependents release (v251)\n"
    "  p.idf = (int)((grid >> 43) & 0x1);      // grid bit 43: ids before the early rows (v251)\n")
# moe8: dependents released at entry, or after the PDL wait
rep("""  M8T(0);
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the unpooler GEMV may launch (it waits)
""", """  M8T(0);
  if (!p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // the unpooler GEMV may launch (it waits)
""")
rep("""  asm volatile("griddepcontrol.wait;" ::: "memory");   // token rows and routing from the previous kernel
  M8T(1);
""", """  asm volatile("griddepcontrol.wait;" ::: "memory");   // token rows and routing from the previous kernel
  M8T(1);
  if (p.ltrig) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");   // v251: moeprep is complete now
""")
# ids first (warp 0) before the early token rows
rep("""  const bool early_bq = p.etma && p.T <= MAXT && !fused && p.amax == 0;
  if (early_bq && warp < NCW) {""", """  const bool early_bq = p.etma && p.T <= MAXT && !fused && p.amax == 0;
  int idr0 = 0, idr1 = 0;   // v251 (p.idf): warp 0's routing ids, loaded ahead of the early token rows
  if (early_bq && p.idf && warp == 0) {
    const int np_ = p.T * TOPK;
    asm volatile("{\\n.reg .pred pv;\\nsetp.ne.u32 pv, %2, 0;\\nmov.b32 %0, 0;\\n@pv ld.global.nc.b32 %0, [%1];\\n}"
                 : "=&r"(idr0) : "l"(p.ids + (lane < np_ ? lane : 0)), "r"((unsigned)(lane < np_)));
    asm volatile("{\\n.reg .pred pv;\\nsetp.ne.u32 pv, %2, 0;\\nmov.b32 %0, 0;\\n@pv ld.global.nc.b32 %0, [%1];\\n}"
                 : "=&r"(idr1) : "l"(p.ids + (lane + 32 < np_ ? lane + 32 : 0)), "r"((unsigned)(lane + 32 < np_)));
  }
  if (early_bq && warp < NCW) {""")
rep("""    int v0 = lane < npairs ? (fused ? S.gids[lane] : __ldg(p.ids + lane)) - ls : -1;
    int v1 = lane + 32 < npairs ? __ldg(p.ids + lane + 32) - ls : -1;""",
    """    const bool idf_ = early_bq && p.idf;
    int v0 = lane < npairs ? (fused ? S.gids[lane] : (idf_ ? idr0 : __ldg(p.ids + lane))) - ls : -1;
    int v1 = lane + 32 < npairs ? (idf_ ? idr1 : __ldg(p.ids + lane + 32)) - ls : -1;""")
# moe8c: hoisted ids / routing weights (flags bit 0)
rep("""                                                    const float* gs2, const unsigned* amask) {
  M8T(61);""", """                                                    const float* gs2, const unsigned* amask, int hoist) {
  M8T(61);""")
rep("""  const int ls = *ls_ptr;
  const float gsl = __ldg(gs2 + lane);   // lane e: expert e's W2 global scale (shuffled per route below)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  M8T(62);
  // ids and routing weights in one round trip, then only the local routes' z slices (all 8 rows at T = 1 is 4x the
  // bytes on one SM: slower)
  int idv[TOPK];
#pragma unroll
  for (int s = 0; s < TOPK; s++) idv[s] = __ldcg(ids + t * TOPK + s);
  const float twv = tid < TOPK ? __ldcg(topw + t * TOPK + tid) : 0.f;
""", """  const int ls = *ls_ptr;
  const float gsl = __ldg(gs2 + lane);   // lane e: expert e's W2 global scale (shuffled per route below)
  int idv[TOPK];
  float twv = 0.f;
  if (hoist) {   // v251: moe8 released this kernel only after its own PDL wait: moeprep's ids / weights are complete
#pragma unroll
    for (int s = 0; s < TOPK; s++) idv[s] = __ldcg(ids + t * TOPK + s);
    twv = tid < TOPK ? __ldcg(topw + t * TOPK + tid) : 0.f;
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  M8T(62);
  // ids and routing weights in one round trip, then only the local routes' z slices (all 8 rows at T = 1 is 4x the
  // bytes on one SM: slower)
  if (!hoist) {
#pragma unroll
    for (int s = 0; s < TOPK; s++) idv[s] = __ldcg(ids + t * TOPK + s);
    twv = tid < TOPK ? __ldcg(topw + t * TOPK + tid) : 0.f;
  }
""")
rep("""                                 amask.numel() ? reinterpret_cast<const unsigned*>(amask.data_ptr<int>()) : (const unsigned*)nullptr) == cudaSuccess,
              "moe8c launch");""", """                                 amask.numel() ? reinterpret_cast<const unsigned*>(amask.data_ptr<int>()) : (const unsigned*)nullptr,
                                 (int)(flags & 1)) == cudaSuccess,
              "moe8c launch");""")
rep("""void moe8c_run(torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor postw, torch::Tensor out,
               torch::Tensor pz, torch::Tensor lz, torch::Tensor gs2, torch::Tensor amask) {""",
    """void moe8c_run(torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor postw, torch::Tensor out,
               torch::Tensor pz, torch::Tensor lz, torch::Tensor gs2, torch::Tensor amask, int64_t flags) {""")
rep("""void moe8c_run(torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor postw, torch::Tensor out,
               torch::Tensor pz, torch::Tensor lz, torch::Tensor gs2, torch::Tensor amask);""",
    """void moe8c_run(torch::Tensor z, torch::Tensor ids, torch::Tensor ls, torch::Tensor topw, torch::Tensor postw, torch::Tensor out,
               torch::Tensor pz, torch::Tensor lz, torch::Tensor gs2, torch::Tensor amask, int64_t flags);""")
# layer knobs: grid bits on moe8_run, flags on moe8c_run
rep("_M8ETMA = int(os.environ.get(\"MUSE_M8ETMA\", \"1\"))   # moe8 T <= 8: early token rows + first stages from the table warp (v250)\n",
    "_M8ETMA = int(os.environ.get(\"MUSE_M8ETMA\", \"1\"))   # moe8 T <= 8: early token rows + first stages from the table warp (v250)\n"
    "_M8IDF = int(os.environ.get(\"MUSE_M8IDF\", \"1\"))   # with _M8ETMA: warp 0's id loads before the early token rows (v251)\n"
    "_M8LTRIG = int(os.environ.get(\"MUSE_M8LTRIG\", \"1\"))   # moe8 releases dependents after its wait; moe8c hoists ids (v251)\n")
n0 = s.count("(_M8ETMA << 41)")
assert n0 >= 3, n0
s = s.replace("(_M8ETMA << 41)", "(_M8ETMA << 41) | (_M8LTRIG << 42) | (_M8IDF << 43)")
# every moe8c_run call: the trailing amask argument gets ', _M8LTRIG' (calls span one or two lines)
calls = list(re.finditer(r"m8\.moe8c_run\(", s))
assert len(calls) == 4, len(calls)
out, pos = [], 0
for m in calls:
    i = m.end()
    depth = 1
    while depth:
        ch = s[i]
        depth += ch == "("
        depth -= ch == ")"
        i += 1
    out.append(s[pos:i - 1] + ", _M8LTRIG)")
    pos = i
s = "".join(out) + s[pos:]
# the fused T = 1 path (moe8 writes the ids itself): moe8c must read them after its wait
fz = s.index("if _MOE8 and T == 1 and _MOE8_FUSE2 and T <= _MOE8_MAXT:")
fz_end = s.index("plz = st[", fz)
seg = s[fz:fz_end]
assert seg.count(", _M8LTRIG)") == 1
s = s[:fz] + seg.replace(", _M8LTRIG)", ", 0)") + s[fz_end:]
s = re.sub(r'"muse_layer_v250(_attn|_moe|_m8|_uk)?"', lambda m: f'"muse_layer_v251{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s), "moe8_run sites", n0, "moe8c_run calls", len(calls))
