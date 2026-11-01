"""v340 = v338 + PRK: the T 9..32 pooler AND router in ONE launch of our UK rd (T <= 16) / wq (T 17..32) kernels over
4608 rows [pooler 4096 | router hi 256 | router lo x 2^8 256] (lo scaled by 2^8 exactly so hi and lo share one 12-bit
base; the router strips decode with their own base), fp32 direct stores into [T, 4608]; moeprep reads p / logits from it
(ldp = ldl = 4608, lo_off 256, clear bit 5: lo x 2^-8). Knob _PRK / MUSE_PRK: bit 1 T 9..16 (rd), bit 2 T 17..32 (wq).
rd: rs < 0 = fp32 out; rs <= -2 also = -2 - (router strip | router base << 10) (OPT 0 instances never read rs).
wq: base = pooler base | router base << 8 | router row group << 16 (Params.base4r / rgr)."""
SRC, OUT = "sub_v338.py", "sub_v340.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


# ---- rd: fp32 output (v337) + per-strip router base
rep("""if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }""",
    """if (!(F11 || FX || VEI) && rs < 0) {   // v340: fp32 output (the PRK pooler + router)
      float* fo = reinterpret_cast<float*>(out);
      if (tok < m) { fo[(size_t)tok * N + row] = v.x; fo[(size_t)tok * N + row + 8] = v.z; }
      if (tok + 1 < m) { fo[(size_t)(tok + 1) * N + row] = v.y; fo[(size_t)(tok + 1) * N + row + 8] = v.w; }
      continue;
    }
    if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }""")
rep("""  const int strip = (blockIdx.x / S) * RT * WR, rank = blockIdx.x % S;   // first of this CTA's WR RT strips
""", """  const int strip = (blockIdx.x / S) * RT * WR, rank = blockIdx.x % S;   // first of this CTA's WR RT strips
  if (!(F11 || FX || VEI) && rs < -1) {   // v340: the router strips decode with their own base
    const int v_ = -rs - 2;
    if (strip >= (v_ & 0x3FF)) base4 = (uint32_t)((v_ >> 10) & 0xFF) * 0x01010101u;
  }
""")
rep("b4, 0); return; }", "b4, f32o); return; }")
rep("cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, 0);",
    "cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, f32o);")
rep("""  const uint32_t b4 = (uint32_t)(base & 0xFF) * 0x01010101u;
  const int rs = (int)(base >> 8);""", """  const uint32_t b4 = (uint32_t)(base & 0xFF) * 0x01010101u;
  const int rs = (int)(base >> 8);
  const int f32o = out.scalar_type() != at::kFloat ? 0 : (base >> 16) ? -2 - (int)(((base >> 16) & 0x3FF) | (((base >> 8) & 0xFF) << 10)) : -1;   // v340""")
rep("#define RD_XLIST RDKC(2, 2, 4, 1, 2, 16) ", "#define RD_XLIST RDKC(2, 2, 8, 1, 2, 16) RDKC(2, 2, 4, 1, 2, 16) ")
# ---- wq: fp32 direct stores + per-row-group router base
rep("""  __nv_bfloat16* out;            // [m, N] (the piecewise cluster epilogue stores directly)
};""", """  __nv_bfloat16* out;            // [m, N] (the piecewise cluster epilogue stores directly)
  float* fout;                   // v340: [m, N] fp32 direct stores (CL 1), the PRK pooler + router
  uint32_t base4r;               // v340: row groups >= rgr (> 0) decode with this base
  int rgr;
};""")
rep("""    const uint32_t cw[4] = {wr[2].x, wr[2].y, wr[2].z, wr[2].w};
    const uint32_t b4 = p.base4;
""", """    const uint32_t cw[4] = {wr[2].x, wr[2].y, wr[2].z, wr[2].w};
    const uint32_t b4 = (p.rgr > 0 && rg >= p.rgr) ? p.base4r : p.base4;   // v340
""")
rep("""  if constexpr (CL == 1) {
    if constexpr (KQ == 1) asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");   // every wgmma retired: the x ring is free""",
    """  if constexpr (CL == 1) {
    if (p.fout) {   // v340: fp32 rows straight from the accumulators (no smem tile, no TMA store)
#pragma unroll
      for (int i = 0; i < NT / 8; i++) {
        const int t = t0 + 8 * i + 2 * cc, rr = row0 + g;
        if (t < p.m) { p.fout[(size_t)t * p.N + rr] = acc[4 * i]; p.fout[(size_t)t * p.N + rr + 8] = acc[4 * i + 2]; }
        if (t + 1 < p.m) { p.fout[(size_t)(t + 1) * p.N + rr] = acc[4 * i + 1]; p.fout[(size_t)(t + 1) * p.N + rr + 8] = acc[4 * i + 3]; }
      }
      return;
    }
    if constexpr (KQ == 1) asm volatile("bar.sync 1, %0;" :: "n"(NCW * 32) : "memory");   // every wgmma retired: the x ring is free""")
rep("""  p.ngrp = N / (64 * (int)NWG);
  p.base4 = (uint32_t)base * 0x01010101u;
  p.so = (int)((abl_dp >> 24) & 1);""", """  p.ngrp = N / (64 * (int)NWG);
  p.so = (int)((abl_dp >> 24) & 1);
  p.base4 = (uint32_t)(base & 0xFF) * 0x01010101u;
  p.base4r = (uint32_t)((base >> 8) & 0xFF) * 0x01010101u;   // v340
  p.rgr = (int)(base >> 16);""")
rep("""  p.xpf = (int)((abl_dp >> 28) & 1);
  p.out = (__nv_bfloat16*)out.data_ptr();
  CUtensorMap xmap, omap;""", """  p.xpf = (int)((abl_dp >> 28) & 1);
  p.out = (__nv_bfloat16*)out.data_ptr();
  p.fout = out.scalar_type() == at::kFloat ? out.data_ptr<float>() : nullptr;   // v340
  TORCH_CHECK(!p.fout || CL == 1, "wq fp32 output: CL 1 only");
  CUtensorMap xmap, omap;""")
# ---- moeprep: lo rows scaled by 2^8 (clear bit 5)
rep("""            lg[k] = lo_off ? __ldcg(lr) + __ldcg(lr + lo_off) : __ldcg(lr);""",
    """            lg[k] = lo_off ? __ldcg(lr) + ((clear & 32) ? 0.00390625f : 1.f) * __ldcg(lr + lo_off) : __ldcg(lr);   // v340: clear bit 5 = lo x 2^8""")
# ---- Python
rep('_UKUNP = int(os.environ.get("MUSE_UKUNP", "11"))',
    '_UKUNP = int(os.environ.get("MUSE_UKUNP", "11"))\n_PRK = int(os.environ.get("MUSE_PRK", "3"))   # v340: bit 1 T 9..16 pooler + router on rd, bit 2 T 17..32 on wq\n_PRK_PREP = 0')
rep("""    if _UKUNP:
        _safe_prep(_uk_prepare, st, weights["unpooler"])
""", """    if _UKUNP:
        _safe_prep(_uk_prepare, st, weights["unpooler"])
    if _PRK or _PRK_PREP:   # v340
        _safe_prep(_uk_prepare_prk, st, weights["pooler"])
""")
rep("""def _uk_prepare(st, w):
""", """def _uk_prepare_prk(st, w):
    \"\"\"v340 PRK: [pooler 4096 | router hi 256 | router lo x 2^8 256] for rd (WK 8, perm) and wq (natural): the pooler and
    the router rows compressed separately (own 12-bit bases), units and escape plans concatenated in row order.\"\"\"
    dev = w.device
    R = torch.cat([st["router_hi"], (st["router_lo"].float() * 256.0).to(torch.bfloat16)], 0).contiguous()
    assert torch.equal((R[256:].float() / 256.0).to(torch.bfloat16), st["router_lo"]), "lo x 2^8 must be exact"
    rdu, rde, wqu, wqe, bases = [], [], [], [], []
    for M in (w.contiguous(), R):
        comp = _uk_compress_bf16(M)
        S, KB = comp["S"], comp["KB"]
        rows, cols, hb, lb = (comp[k].cpu() for k in ("rows", "cols", "hb", "lb"))
        KU = KB // 8
        rdu.append(comp["units"][:S].view(S, 1, 1, 8, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * 8, 1536))
        pr_ = _uk_plan_rd(S, KB, 8, 1, rows, cols, hb, lb, 1)[:, :, 0]
        assert bool((pr_[:, 16:] == -1).all()), "prk rd: more than 16 escape records in a warp"
        rde.append(pr_[:, :16].to(dev))
        cn = _uk_compress_nat(M)
        assert cn["base"] == comp["base"]
        wqu.append(_uk_wq_stream(_uk_wg_units(cn["units"], 1), KB, 1))
        wqe.append(_uk_plan_wq(S, KB, 1, 1, comp["rows"], comp["cols"], comp["hb"], 4).to(dev))
        bases.append(comp["base"])
    st["prk_rd_units"] = torch.cat(rdu, 1).contiguous()
    st["prk_rd_esc"] = torch.cat(rde, 0).contiguous()
    st["prk_wq_units"] = torch.cat(wqu, 1).contiguous()
    st["prk_wq_esc"] = torch.cat(wqe, 0).contiguous()
    st["prk_KB"] = KB
    st["prk_rd_base"] = bases[0] | (bases[1] << 8) | ((D_EXPERT // 16) << 16)    # router strips from 256
    st["prk_wq_base"] = bases[0] | (bases[1] << 8) | ((D_EXPERT // 64) << 16)    # router row groups from 64
    st["prk_out"] = torch.zeros((GEMV_MAX_T, D_EXPERT + 2 * N_EXPERTS), dtype=torch.float32, device=dev)
    st["prk_dbg"] = torch.zeros(0, dtype=torch.int64, device=dev)


def _uk_prepare(st, w):
""")
rep("""        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""",
    """        if _PRK and 8 < T and (_PRK & (1 if T <= 16 else 2)) and "prk_rd_units" in st:   # v340
            po = st["prk_out"][:T]
            if T <= 16:
                _uk_mod().rd_run(st["prk_rd_units"], h, po, st["prk_rd_esc"], st["prk_KB"], st["prk_rd_base"], 2, 2, 8, 1, 1, 49)
            else:
                _uk_mod().wq_run(st["prk_wq_units"], h, po, st["prk_wq_esc"], st["prk_KB"], st["prk_wq_base"], 32, 1, 1, 16, 8, st["prk_dbg"],
                                 (1 << 16) | (4 << 20) | (1 << 24))
            p, logits = po, po[:, D_EXPERT:]
        else:
          ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""")
rep('"muse_layer_v329_uk"', '"muse_layer_v340_uk"')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
