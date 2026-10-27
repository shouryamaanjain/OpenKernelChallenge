"""v178 = v177 + launch-completion edges after the T > 32 cuBLAS GEMMs. cuBLAS kernels never execute
griddepcontrol.launch_dependents, so the layer's kernels after them (attention after qkv, bnd5 after the o-proj and the
unpooler) started only when the GEMM had completed and their pre-wait work (KV gathers, stream-row bulk copies) never
overlapped it. Inside stream capture, lc_edge() rewrites the stream's capture dependencies: every kernel node it depends
on gets edge data {from_port = cudaGraphKernelNodePortLaunchCompletion, type = cudaGraphDependencyTypeProgrammatic}, so
the next kernel launches once all of the GEMM's blocks have begun; its griddepcontrol.wait still waits for the GEMM's
completion and memory flush (dev/lc_edge.py: probe blocks start 1.3 us into a 26 us GEMM, the wait returns at its end,
data checked). The next launch must NOT carry the PDL attribute (it would replace the edge): the main extension's
launch_pdl drops it once after lc_edge(), the attention takes flag bit 25. attn8q (verify16/32 full): only the consumer
warps (tid < 512) execute griddepcontrol.wait; its gatherer reads only the page table and cached K/V below the sequence
length (the block's new rows come from shared memory after the consumers' staging), as attn8g / attn8g3 already do.
Eager calls (not capturing) are unchanged. Knob _LCE (default 1).  python build_v178.py [base] [out] [tag]"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v177.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v178.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v178"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (s.count(old), old[:160])
    s = s.replace(old, new)


# ---- main extension: one-shot "no PDL attribute" for the launch after lc_edge(), and lc_edge() itself
rep("""static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args&&... args) {
    cudaLaunchConfig_t cfg = {};""", """static void launch_pdl(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, Args&&... args) {
    extern int g_lc_pending;   // set by lc_edge(): this launch keeps the launch-completion edge (no PDL attribute)
    cudaLaunchConfig_t cfg = {};""")
rep("""    cfg.attrs = attr; cfg.numAttrs = nopdl ? 0 : 1;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kern, std::forward<Args>(args)...);""",
    """    cfg.attrs = attr; cfg.numAttrs = (nopdl || g_lc_pending) ? 0 : 1;
    g_lc_pending = 0;
    cudaError_t e = cudaLaunchKernelEx(&cfg, kern, std::forward<Args>(args)...);""")
rep("""int64_t lts_version() { return (int64_t)cublasLtGetVersion(); }""",
    """int64_t lts_version() { return (int64_t)cublasLtGetVersion(); }

// Launch-completion edge (see build_v178.py): while the stream is capturing, the kernel nodes the next captured node will
// depend on get {LaunchCompletion, Programmatic} edges; the next launch_pdl launches without the PDL attribute. Returns the
// number of edges rewritten (0 when not capturing: nothing changes). arm = 1: the next launch_pdl of this extension drops
// the PDL attribute (arm = 0 when another module makes the next launch).
int g_lc_pending = 0;
int64_t lc_edge(int64_t arm) {
  cudaStream_t st = at::cuda::getCurrentCUDAStream();
  cudaStreamCaptureStatus cs; const cudaGraphNode_t* deps = nullptr; const cudaGraphEdgeData* ed = nullptr; size_t nd = 0;
  if (cudaStreamGetCaptureInfo(st, &cs, nullptr, nullptr, &deps, &ed, &nd) != cudaSuccess || cs != cudaStreamCaptureStatusActive || nd == 0)
    return 0;
  std::vector<cudaGraphNode_t> d(deps, deps + nd);
  std::vector<cudaGraphEdgeData> nde(nd);
  int64_t n = 0;
  for (size_t i = 0; i < nd; i++) {
    if (ed) nde[i] = ed[i]; else memset(&nde[i], 0, sizeof(cudaGraphEdgeData));
    cudaGraphNodeType ty;
    if (cudaGraphNodeGetType(d[i], &ty) == cudaSuccess && ty == cudaGraphNodeTypeKernel) {
      memset(&nde[i], 0, sizeof(cudaGraphEdgeData));
      nde[i].from_port = cudaGraphKernelNodePortLaunchCompletion;
      nde[i].type = cudaGraphDependencyTypeProgrammatic;
      n++;
    }
  }
  if (n == 0) return 0;
  TORCH_CHECK(cudaStreamUpdateCaptureDependencies(st, d.data(), nde.data(), nd, cudaStreamSetCaptureDependencies) == cudaSuccess,
              "lc_edge: cudaStreamUpdateCaptureDependencies");
  g_lc_pending = (int)arm;
  return n;
}""")
rep('int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);\n',
    'int64_t lts_run(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor cfg, torch::Tensor ws, int64_t layout);\nint64_t lc_edge(int64_t arm);\n')
rep('"bnd4", "bnd5", "lts_run"],', '"bnd4", "bnd5", "lts_run", "lc_edge"],')

# ---- attention: flag bit 25 = launch without the PDL attribute (the launch-completion edge stays)
rep("""  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 2;
  if (L == 8 && (window != 0 || (pt_prefetch & 32))) {""", """  at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[1].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = (pt_prefetch & 33554432) ? 1 : 2;   // layer: bit 25 = keep the launch-completion edge (no PDL attribute)
  if (L == 8 && (window != 0 || (pt_prefetch & 32))) {""")
# attn8q: consumers-only PDL wait
rep("""  cluster_arrive();
  asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  if (tid < 512)   // the consumers load the query/key/value rows (the gatherer's copy groups hold only its own loads)
  for (int k = tid; k < (NQ + NKV) * 8; k += 512) {""", """  cluster_arrive();
  // layer: only the consumers wait for the qkv GEMM; the gatherer reads the page table and cached keys / values below
  // the sequence length (inputs) and the block's new rows from shared memory after the consumers' staging
  if (tid < 512) asm volatile("griddepcontrol.wait;" ::: "memory");  // qkv comes from the previous kernel
  if (tid < 512)   // the consumers load the query/key/value rows (the gatherer's copy groups hold only its own loads)
  for (int k = tid; k < (NQ + NKV) * 8; k += 512) {""")

# ---- kernel_fn: the three edges at T > 32
rep("""    gpart = _gpart(st, max(1, B * Ka * L * 16 * 68 if Ka > 1 else 1), dev)
    og = torch.empty((T, 1024), device=dev, dtype=torch.bfloat16)
    chunk = -(-max_pages * ps // (Ka * Ca)) if not window else 0
""", """    gpart = _gpart(st, max(1, B * Ka * L * 16 * 68 if Ka > 1 else 1), dev)
    og = torch.empty((T, 1024), device=dev, dtype=torch.bfloat16)
    chunk = -(-max_pages * ps // (Ka * Ca)) if not window else 0
    lce = 33554432 if (T > GEMV_MAX_T and _LCE and ext.lc_edge(0) > 0) else 0   # attention right after the qkv GEMM
""")
rep("""                         | ((1 << 22) if (L == 8 and window and _A_LTRIG8) else 0), cfg["sm_scale"] * cfg["qk_scale_factor"])""",
    """                         | ((1 << 22) if (L == 8 and window and _A_LTRIG8) else 0) | lce, cfg["sm_scale"] * cfg["qk_scale_factor"])""")
rep("""    elif _BND5:
        ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1 | (2 * _BND5_TPC1))""",
    """    elif _BND5:
        if _LCE:
            ext.lc_edge(1)   # bnd5 right after the o-proj GEMM
        ext.bnd5(a, a, 0, data["stream"], st["a1"], st["b1"], st["g_preffn"], s1, h, 1e-8, 1e-5, st["nozb"][:0], 1 | (2 * _BND5_TPC1))""")
rep("""    elif _BND5:
        ext.bnd5(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 2 * _BND5_TPC1)""",
    """    elif _BND5:
        if _LCE:
            ext.lc_edge(1)   # bnd5 right after the unpooler GEMM
        ext.bnd5(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 2 * _BND5_TPC1)""")
rep("""_PCAP = int(os.environ.get("MUSE_PCAP", "0"))""",
    """_LCE = int(os.environ.get("MUSE_LCE", "1"))   # T > 32: launch-completion edges after the cuBLAS GEMMs (build_v178.py)
_PCAP = int(os.environ.get("MUSE_PCAP", "0"))""")
s = re.sub(r'"muse_layer_v177(_\w+)?"', lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
