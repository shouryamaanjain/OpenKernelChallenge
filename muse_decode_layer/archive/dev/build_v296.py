"""v296 = v295 + no torch.mm on the timed path. Unpinned (GEMM, T) pairs (T = 33..527 except 128 / 256) and pairs where
the search kept cuBLAS used torch.mm, whose cuBLAS workspace is PyTorch-managed: a later CUDA graph capture in the same
process (the SGLang baseline's, in dev/nearby.py) invalidates it, and replaying our graph then faults (illegal address,
batch 48 decode; fixed by CUBLAS_WORKSPACE_CONFIG=:0:0, so it is the workspace). Now those GEMMs run through our own
cuBLASLt path (lts_run, persistent workspace st["lt_ws"]) with the cuBLASLt heuristic's top config for that exact shape
(lts_heur, computed once per (GEMM, T, dtype) at capture time, host-side only). torch.mm stays only as a last resort.
usage: python dev/build_v296.py   (reads sub_v295.py, writes sub_v296.py)"""
SRC, OUT = "sub_v295.py", "sub_v296.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


rep("int64_t lts_version() { return (int64_t)cublasLtGetVersion(); }",
"""int64_t lts_version() { return (int64_t)cublasLtGetVersion(); }

torch::Tensor lts_heur(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t odt) {   // v296: top heuristic config
  auto& d = lts::desc((int)m, (int)n, (int)k, (int)layout, (int)odt);
  cublasLtMatmulPreference_t pref;
  cublasLtMatmulPreferenceCreate(&pref);
  uint64_t wsb = (uint64_t)wsmax;
  cublasLtMatmulPreferenceSetAttribute(pref, CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES, &wsb, sizeof(wsb));
  cublasLtMatmulHeuristicResult_t res[8]; int got = 0;
  torch::Tensor out = torch::zeros({0}, torch::kInt64);
  if (cublasLtMatmulAlgoGetHeuristic(lts::handle(), d.op, d.a, d.b, d.d, d.d, pref, 8, res, &got) == CUBLAS_STATUS_SUCCESS) {
    for (int i = 0; i < got; i++) {
      if (res[i].state != CUBLAS_STATUS_SUCCESS) continue;
      const int64_t ws = lts::check(d, res[i].algo, wsmax);
      if (ws < 0) continue;
      lts::Cfg c = lts::get_cfg(res[i].algo);
      cublasLtMatmulAlgo_t b{};
      if (!lts::make_algo(c, b, (int)odt) || lts::check(d, b, wsmax) < 0) continue;
      out = lts::pack({c}, {ws});
      break;
    }
  }
  cublasLtMatmulPreferenceDestroy(pref);
  return out;
}""")
rep("torch::Tensor lts_words(torch::Tensor words, int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t odt);\n",
    "torch::Tensor lts_words(torch::Tensor words, int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t odt);\n"
    "torch::Tensor lts_heur(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t odt);\n")
rep('"lts_words", "bnd6"]', '"lts_words", "bnd6", "lts_heur"]')
rep('_ext = load_inline("muse_layer_v295", ', '_ext = load_inline("muse_layer_v296", ')
rep('''    ch = st["lt"].get((name, x.shape[0]))
    w = st[_LT_W[name]]
    if ch is None:
        if out.dtype == torch.float32:''', '''    ch = st["lt"].get((name, x.shape[0]))
    w = st[_LT_W[name]]
    if ch is None:   # v296: no torch.mm in the graph (its PyTorch-managed cuBLAS workspace can be invalidated)
        key = (name, x.shape[0], out.dtype)
        auto = st.setdefault("lt_auto", {})
        if key not in auto:
            hc = _load().lts_heur(x.shape[0], w.shape[0], w.shape[1], 0, st["lt_ws"].numel(), 1 if out.dtype == torch.float32 else 0)
            auto[key] = (0, hc[0].clone()) if hc.numel() else None
        ch = auto[key]
    if ch is None:   # last resort (no heuristic config for this shape)
        if out.dtype == torch.float32:''')
# the workspace exists even with the search / pins off
rep('''    st["lt"] = {}
    if not _LT_ON:
        return''', '''    st["lt"] = {}
    st["lt_ws"] = torch.empty(32 << 20, dtype=torch.uint8, device=dev)   # v296: also the unpinned GEMMs' workspace
    if not _LT_ON:
        return''')
rep('''    ext = _load()
    st["lt_ws"] = torch.empty(32 << 20, dtype=torch.uint8, device=dev)
''', '''    ext = _load()
''')
compile(s, OUT, "exec")
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
