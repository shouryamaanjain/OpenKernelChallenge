"""v337 = v336 + PRUK: the T 9..32 pooler on our UK rd (T <= 16) / wq (T 17..32) kernels (4096 rows, natural 12-bit
format, FP32 direct stores into p) after a router-only wgemmc (512 hi / lo rows, ct format, red.add into logits);
default off (knob _PRUK / MUSE_PRUK: bit 1 = T 9..16 on rd, bit 2 = T 17..32 on wq).
rd: FP32 output when the launch passes rs = -1 (rs is only read by the F11 / FX / VEI instances); wq: Params.fout."""
SRC, OUT = "sub_v336.py", "sub_v337.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


# rd::kern epilogue: FP32 stores when rs < 0 (OPT 0 instances never read rs otherwise)
rep("""if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }""",
    """if (!(F11 || FX || VEI) && rs < 0) {   // v337: fp32 output (the PRUK pooler)
      float* fo = reinterpret_cast<float*>(out);
      if (tok < m) { fo[(size_t)tok * N + row] = v.x; fo[(size_t)tok * N + row + 8] = v.z; }
      if (tok + 1 < m) { fo[(size_t)(tok + 1) * N + row] = v.y; fo[(size_t)(tok + 1) * N + row + 8] = v.w; }
      continue;
    }
    if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }""")
rep("b4, 0); return; }", "b4, f32o); return; }")
rep("cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, 0);",
    "cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, f32o);")
rep("""  const uint32_t b4 = (uint32_t)(base & 0xFF) * 0x01010101u;
  const int rs = (int)(base >> 8);""", """  const uint32_t b4 = (uint32_t)(base & 0xFF) * 0x01010101u;
  const int rs = (int)(base >> 8);
  const int f32o = out.scalar_type() == at::kFloat ? -1 : 0;   // v337""")
# wq: fp32 direct stores (CL == 1 path) when Params.fout is set
rep("""  __nv_bfloat16* out;            // [m, N] (the piecewise cluster epilogue stores directly)
};""", """  __nv_bfloat16* out;            // [m, N] (the piecewise cluster epilogue stores directly)
  float* fout;                   // v337: [m, N] fp32 direct stores (CL 1), the PRUK pooler
};""")
rep("""  if constexpr (CL == 1) {
    if constexpr (KQ == 1) asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");   // every wgmma retired: the x ring is free""",
    """  if constexpr (CL == 1) {
    if (p.fout) {   // v337: fp32 rows straight from the accumulators (no smem tile, no TMA store)
#pragma unroll
      for (int i = 0; i < NT / 8; i++) {
        const int t = t0 + 8 * i + 2 * cc, rr = row0 + g;
        if (t < p.m) { p.fout[(size_t)t * p.N + rr] = acc[4 * i]; p.fout[(size_t)t * p.N + rr + 8] = acc[4 * i + 2]; }
        if (t + 1 < p.m) { p.fout[(size_t)(t + 1) * p.N + rr] = acc[4 * i + 1]; p.fout[(size_t)(t + 1) * p.N + rr + 8] = acc[4 * i + 3]; }
      }
      return;
    }
    if constexpr (KQ == 1) asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");   // every wgmma retired: the x ring is free""")
rep("""  p.xpf = (int)((abl_dp >> 28) & 1);
  p.out = (__nv_bfloat16*)out.data_ptr();
  CUtensorMap xmap, omap;""", """  p.xpf = (int)((abl_dp >> 28) & 1);
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.fout = out.scalar_type() == at::kFloat ? out.data_ptr<float>() : nullptr;   // v337
  TORCH_CHECK(!p.fout || CL == 1, "wq fp32 output: CL 1 only");
  CUtensorMap xmap, omap;""")
# Python: knob, prepare (router-only ct stream + the pooler's rd / wq streams), dispatch
rep('_UKUNP = int(os.environ.get("MUSE_UKUNP", "11"))',
    '_UKUNP = int(os.environ.get("MUSE_UKUNP", "11"))\n_PRUK = int(os.environ.get("MUSE_PRUK", "0"))   # v337: bit 1 T 9..16 pooler on rd, bit 2 T 17..32 on wq (router on wgemmc)')
rep("""        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""",
    """        if _PRUK and 8 < T and (_PRUK & (1 if T <= 16 else 2)) and "pk_rd_units" in st:   # v337
            ext.wgemmc(*st["rt_c"], h, p, logits, 2 * N_EXPERTS, 0, N_EXPERTS, _NOZERO[0], _PREW | (_pc_field(T) << 8), st["nozi"])
            if T <= 16:
                _uk_mod().rd_run(st["pk_rd_units"], h, p, st["pk_rd_esc"], st["pk_KB"], st["pk_base"], 2, 2, 8, 1, 1, 49)
            else:
                _uk_mod().wq_run(st["pk_wq_units"], h, p, st["pk_wq_esc"], st["pk_KB"], st["pk_base"], 32, 1, 1, 16, 8, st["uk_dbg"],
                                 (1 << 16) | (4 << 20) | (1 << 24))
        else:
          ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""")
open(OUT, "w").write(s)
print("pass 1 written; now fix the continuation lines of the wrapped wgemmc call")

s = open(OUT).read()
rep('_PRUK = int(os.environ.get("MUSE_PRUK", "0"))   # v337: bit 1 T 9..16 pooler on rd, bit 2 T 17..32 on wq (router on wgemmc)',
    '_PRUK = int(os.environ.get("MUSE_PRUK", "0"))   # v337: bit 1 T 9..16 pooler on rd, bit 2 T 17..32 on wq (router on wgemmc)\n'
    '_PRUK_PREP = 0   # v337: build the PRUK streams in prepare even with _PRUK 0 (A/B probes)')
rep("""    if _UKUNP:
        _safe_prep(_uk_prepare, st, weights["unpooler"])
""", """    if _UKUNP:
        _safe_prep(_uk_prepare, st, weights["unpooler"])
    if _PRUK or _PRUK_PREP:   # v337
        _safe_prep(_uk_prepare_pooler, st, weights["pooler"])
""")
rep("""def _uk_prepare(st, w):
""", """def _uk_prepare_pooler(st, w):
    \"\"\"v337 PRUK: the pooler [4096, 8192] for rd (WK 8, perm format) and wq (natural format), and the router's hi / lo rows
    [512, 8192] as their own ct stream for a router-only wgemmc.\"\"\"
    dev = w.device
    comp = _uk_compress_bf16(w.contiguous())
    S, KB = comp["S"], comp["KB"]
    rows, cols, hb, lb = (comp[k].cpu() for k in ("rows", "cols", "hb", "lb"))
    KU = KB // 8
    st["pk_rd_units"] = comp["units"][:S].view(S, 1, 1, 8, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * 8, 1536).contiguous()
    pr_ = _uk_plan_rd(S, KB, 8, 1, rows, cols, hb, lb, 1)[:, :, 0]
    assert bool((pr_[:, 16:] == -1).all()), "pooler rd: more than 16 escape records in a warp"
    st["pk_rd_esc"] = pr_[:, :16].contiguous().to(dev)
    cn = _uk_compress_nat(w.contiguous())
    assert cn["base"] == comp["base"]
    st["pk_wq_units"] = _uk_wq_stream(_uk_wg_units(cn["units"], 1), KB, 1)
    st["pk_wq_esc"] = _uk_plan_wq(S, KB, 1, 1, comp["rows"], comp["cols"], comp["hb"], 4).to(dev)
    st["pk_base"], st["pk_KB"] = comp["base"], KB
    st["pk_dbg"] = torch.zeros(0, dtype=torch.int64, device=dev)
    st["rt_c"] = _ct_compress(torch.cat([st["router_hi"], st["router_lo"]], 0).contiguous())


def _uk_prepare(st, w):
""")
rep("""_uk_mod().wq_run(st["pk_wq_units"], h, p, st["pk_wq_esc"], st["pk_KB"], st["pk_base"], 32, 1, 1, 16, 8, st["uk_dbg"],""",
    """_uk_mod().wq_run(st["pk_wq_units"], h, p, st["pk_wq_esc"], st["pk_KB"], st["pk_base"], 32, 1, 1, 16, 8, st["pk_dbg"],""")
rep("#define RD_XLIST RDKC(2, 2, 4, 1, 2, 16) ", "#define RD_XLIST RDKC(2, 2, 8, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 16) ")   # v337: the pooler's rd
# module names: new UK / main builds must not collide with v336's cached extensions
rep('"muse_layer_v329_uk"', '"muse_layer_v337_uk"')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
