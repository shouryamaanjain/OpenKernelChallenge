"""v293 = v292 + batched cuBLASLt layouts in the T >= 128 GEMM search. The layout code's bits 4+ hold a batch count B:
the output features split into B strided batches (weight stride = its n/B rows, x shared (stride 0), output stride
n/B columns), base layouts 0 (W [n][k], TN) and 1 (W^T [k][n], NN). Extra pinned candidates: the H200-searched picks
of alygg77's public layer (_GRAFT_LT_PICKS, their 'tn' / 'nn' modes = our layouts 0 / 1; picks follow cuBLASLt plan
pins posted by Matsvei (kernarc 'matvey'), Apache-2.0 as challenge submissions), converted from the raw algo words to
our attribute config by lts_words(). The search graph-times them with the rest and keeps the fastest exact one.
usage: python dev/build_v293.py   (reads sub_v292.py, writes sub_v293.py)"""
SRC, OUT = "sub_v292.py", "sub_v293.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:90], n)
    s = s.replace(old, new)


# ---- CUDA: batched descriptors
rep("""  const bool row = layout >= 2, packed = layout & 1;
  cublasOperation_t ta, tb;
  if (!row) {
    ta = packed ? CUBLAS_OP_N : CUBLAS_OP_T; tb = CUBLAS_OP_N;
    if (packed) cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, n, k, n);   // W^T [k][n] = col-major n x k, ld n
    else cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, n, k);          // W [n][k] = col-major k x n, ld k
    cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, k);
    cublasLtMatrixLayoutCreate(&d.d, dt, n, m, n);
  } else {""",
"""  const bool row = (layout & 3) >= 2, packed = layout & 1;
  const int nb = layout >> 4 > 1 ? layout >> 4 : 1;   // v293: batch count (output features split in nb strided batches)
  cublasOperation_t ta, tb;
  if (!row) {
    ta = packed ? CUBLAS_OP_N : CUBLAS_OP_T; tb = CUBLAS_OP_N;
    const int nn = n / nb;
    if (packed) cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, nn, k, n);   // W^T [k][n] = col-major n x k, ld n
    else cublasLtMatrixLayoutCreate(&d.a, CUDA_R_16BF, k, nn, k);          // W [n][k] = col-major k x n, ld k
    cublasLtMatrixLayoutCreate(&d.b, CUDA_R_16BF, k, m, k);
    cublasLtMatrixLayoutCreate(&d.d, dt, nn, m, n);
    if (nb > 1) {
      const int32_t cnt = nb;
      const int64_t sa = packed ? (int64_t)nn : (int64_t)k * nn, sb = 0, sd = nn;
      cublasLtMatrixLayoutSetAttribute(d.a, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &cnt, sizeof(cnt));
      cublasLtMatrixLayoutSetAttribute(d.b, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &cnt, sizeof(cnt));
      cublasLtMatrixLayoutSetAttribute(d.d, CUBLASLT_MATRIX_LAYOUT_BATCH_COUNT, &cnt, sizeof(cnt));
      cublasLtMatrixLayoutSetAttribute(d.a, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sa, sizeof(sa));
      cublasLtMatrixLayoutSetAttribute(d.b, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sb, sizeof(sb));
      cublasLtMatrixLayoutSetAttribute(d.d, CUBLASLT_MATRIX_LAYOUT_STRIDED_BATCH_OFFSET, &sd, sizeof(sd));
    }
  } else {""")
rep("""  const float alpha = 1.f, beta = 0.f;
  const bool row = layout >= 2;""", """  const float alpha = 1.f, beta = 0.f;
  const bool row = (layout & 3) >= 2;""")
# raw algo words -> our attribute config (+ workspace), or an empty tensor when the algo does not fit this problem
rep("int64_t lts_version() { return (int64_t)cublasLtGetVersion(); }",
"""int64_t lts_version() { return (int64_t)cublasLtGetVersion(); }

torch::Tensor lts_words(torch::Tensor words, int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t odt) {
  auto& d = lts::desc((int)m, (int)n, (int)k, (int)layout, (int)odt);
  cublasLtMatmulAlgo_t a{};
  auto wc = words.cpu();
  for (int j = 0; j < 8; j++) a.data[j] = (uint64_t)wc[j].item<int64_t>();
  const int64_t ws = lts::check(d, a, wsmax);
  if (ws < 0) return torch::zeros({0}, torch::kInt64);
  lts::Cfg c = lts::get_cfg(a);
  cublasLtMatmulAlgo_t b{};
  if (!lts::make_algo(c, b, (int)odt) || lts::check(d, b, wsmax) < 0) return torch::zeros({0}, torch::kInt64);
  return lts::pack({c}, {ws});
}""")
rep("torch::Tensor lts_expand(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, torch::Tensor cfgs, int64_t odt);\n",
    "torch::Tensor lts_expand(int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, torch::Tensor cfgs, int64_t odt);\n"
    "torch::Tensor lts_words(torch::Tensor words, int64_t m, int64_t n, int64_t k, int64_t layout, int64_t wsmax, int64_t odt);\n")
rep('"lts_run", "lts_enum", "lts_expand", "lc_edge", "wgemmz", "bnd4z"]', '"lts_run", "lts_enum", "lts_expand", "lc_edge", "wgemmz", "bnd4z", "lts_words"]')
rep('_ext = load_inline("muse_layer_v287", ', '_ext = load_inline("muse_layer_v293", ')

# ---- python: graft picks as extra pinned candidates
rep("_LT_W = {\"qkv\": \"qkv\",", """# v293: alygg77's public layer's H200 cuBLASLt picks (raw algo words; batched layouts), our names / layouts:
# (name, T) -> (layout | batch << 4, words). Their 'tn' = our layout 0 (W [n][k]), 'nn' = layout 1 (W^T [k][n]).
_LT_GRAFT = {
    ("pr", 256): (0 | 2 << 4, [785979015234, 4294967331, 0, 562949953421312, 558779540176897, 60129542158, 292057776128, 0]),
    ("pr", 128): (0, [575525617730, 4294967331, 0, 1970324836974598, 558779540176897, 60129542158, 292057776128, 0]),
    ("o", 256): (1 | 2 << 4, [85899345986, 4294967331, 0, 1407374883553286, 558779540176897, 60129542158, 292058693646, 0]),
    ("unp", 256): (1 | 2 << 4, [85899345986, 4294967331, 0, 1407374883553287, 558779540176897, 60129542158, 292058693646, 0]),
    ("unp", 128): (1 | 2 << 4, [77309411394, 4294967331, 0, 1407374883553283, 558779540176897, 60129542158, 292058693646, 0]),
    ("qkv", 128): (0 | 16 << 4, [395136991298, 4294967331, 0, 1407374883553282, 558779540176897, 60129542158, 292058693646, 0]),
    ("o", 128): (1 | 8 << 4, [77309411394, 4294967331, 0, 1407374883553283, 558779540176897, 60129542158, 292058693646, 0]),
}
_LT_GRAFT_ON = int(os.environ.get("MUSE_LT_GRAFT", "1"))
_LT_W = {"qkv": "qkv",""")
rep("""        pinned = [(L, torch.tensor(list(c) + [0], dtype=torch.int64)) for L, c in cands]""",
"""        pinned = [(L, torch.tensor(list(c) + [0], dtype=torch.int64)) for L, c in cands]
        if _LT_GRAFT_ON and (nm, T) in _LT_GRAFT:   # v293: the public layer's H200 pick (batched layout) as one more candidate
            gL, gw = _LT_GRAFT[(nm, T)]
            try:
                gc = ext.lts_words(torch.tensor(gw, dtype=torch.int64), T, st[_LT_W[nm]].shape[0], st[_LT_W[nm]].shape[1], gL,
                                   st["lt_ws"].numel(), 1 if _LT_ODT[nm] == torch.float32 else 0)
                if gc.numel():
                    pinned.append((gL, gc[0].clone()))
                print(f"lt graft {nm} T={T}: layout {gL & 3} batch {gL >> 4} {'ok ' + str([int(v) for v in gc[0].tolist()]) if gc.numel() else 'not applicable'}", flush=True)
            except Exception as e_:
                print(f"lt graft {nm} T={T}: {type(e_).__name__}: {str(e_)[:80]}", flush=True)""")
compile(s, OUT, "exec")
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
