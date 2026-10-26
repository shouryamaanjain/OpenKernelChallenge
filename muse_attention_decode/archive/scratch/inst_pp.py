import re, sys
def instrument(src_path, dst_path, mod):
    s = open(src_path).read()
    m = re.search(r'load_inline\("([^"]+)"', s); s = s.replace(m.group(0), f'load_inline("{mod}"')
    s = s.replace("struct Params {", "struct Params {\n  long long* ph;", 1)
    s = s.replace("DEVI uint32_t smem_u32(", 'DEVI uint32_t CK() { uint32_t r; asm volatile("mov.u32 %0, %%clock;" : "=r"(r) :: "memory"); return r; }\nDEVI uint32_t smem_u32(', 1)
    s = s.replace("int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale) {",
                  "int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale, torch::Tensor ph) {", 1)
    s = s.replace("  Params p;\n", "  Params p;\n  p.ph = reinterpret_cast<long long*>(ph.data_ptr());\n", 1)
    s = s.replace("int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale);",
                  "int64_t K, int64_t C, int64_t chunk, int64_t pt_prefetch, double qk_scale, torch::Tensor ph);", 1)
    s = s.replace("\n_mod = None\n", "\n_mod = None\nPH = torch.zeros(4096 * 64, dtype=torch.int64, device='cuda')\n", 1)
    s = s.replace('cfg["sm_scale"] * cfg["qk_scale_factor"])\n    return out', 'cfg["sm_scale"] * cfg["qk_scale_factor"], PH)\n    return out', 1)
    k0 = s.index("attn8q_kernel(Params p, int chunk)")
    def rep_after(old, new):
        nonlocal s
        i = s.find(old, k0)
        if i < 0:
            print("MISSING in", src_path, ":", old[:120]); sys.exit(1)
        s = s[:i] + new + s[i + len(old):]
    rep_after("""    auto issue_qk = [&](int it) {
      if (it < ntiles) mbar_wait_cta(full0 + 8 * (it % QS), (it / QS) & 1);""",
              """    uint32_t tFW = 0, tW0 = 0, tTOT = 0, tSM = 0, nit = 0;
    auto issue_qk = [&](int it) {
      const uint32_t cfw = CK();
      if (it < ntiles) mbar_wait_cta(full0 + 8 * (it % QS), (it / QS) & 1);
      tFW += CK() - cfw;""")
    rep_after("""    for (int it = par; it < ntiles; it += 2) {
""", """    for (int it = par; it < ntiles; it += 2) {
      const uint32_t cit = CK();
""")
    rep_after("""softmax_h(sh, R, cs8, a8, pr, alpha);""", """{ const uint32_t csm = CK(); softmax_h(sh, R, cs8, a8, pr, alpha); tSM += CK() - csm; }""")
    rep_after("""      issue_qk(it + 2);
      wg_commit();
      wg_wait0();""", """      issue_qk(it + 2);
      wg_commit();
      const uint32_t cw0 = CK();
      wg_wait0();
      tW0 += CK() - cw0; tTOT += CK() - cit; nit++;""")
    rep_after("""    // ---- 4c. push partial rows: row (token 2*cwp + hf""", """    if (lane == 0) { long long* r = p.ph + (size_t)(blockIdx.y * gridDim.x + blockIdx.x) * 64 + (w * 4 + cwp) * 4;
      r[0] = tFW; r[1] = tW0; r[2] = tSM; r[3] = ((long long)nit << 32) | tTOT; }
    // ---- 4c. push partial rows: row (token 2*cwp + hf""")
    open(dst_path, 'w').write(s)
    print("wrote", dst_path)
for a, b, c in [('sub_v181co.py', 'sub_v181co_pp.py', 'muse_attn_v181co_pp'), ('../sub_v181.py', 'sub_v181_pp.py', 'muse_attn_v181_pp'), ('sub_v181contb2.py', 'sub_v181contb2_pp.py', 'muse_attn_v181contb2_pp')]:
    instrument(a, b, c)
