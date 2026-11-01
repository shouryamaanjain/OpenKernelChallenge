"""v342 = v341 with the rd launch as 2-CTA clusters (CS 2, WK 4: same 16 x 1024 escape granularity, 576 small CTAs)
v341 = v338 + PRK3: the T 9..16 pooler AND router (hi, lo) in ONE rd launch over 4608 rows [pooler 4096 | hi 256 | lo 256],
three 12-bit bases (pooler / hi / lo strips), 32 escape slots per warp (OPT bit 17: rd::kern ESR 32 instance; the router
lo rows need up to ~18), fp32 direct stores into [T, 4608]; moeprep reads p / logits from it (ldp = ldl = 4608, lo_off
256). Knob _PRK / MUSE_PRK (bit 1). rd_run: base bit 40 = PRK mode; base = pool | hi << 8 | lo << 16 | rstrip << 24."""
SRC, OUT = "sub_v338.py", "sub_v342.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:120], n)
    s = s.replace(old, new)


# rd::kern: ESR per instance (OPT bit 17), fp32 output (rs < 0), per-strip bases (rs <= -2)
a = s.index("__global__ void __launch_bounds__(WR * WK * 32, OB) kern(")
b = s.index("void rd_run(torch::Tensor w", a)
body = s[a:b]
for old in ("* RD_ESR + (lane < RD_ESR ? lane : 0);", "if (lane < RD_ESR) asm volatile(\"ld.global.nc.u32 %0, [%1];\" : \"=r\"(er_) : \"l\"(escw)); }",
            "rnext = eidx < RD_ESR ? "):
    assert old in body, old
body = body.replace("* RD_ESR + (lane < RD_ESR ? lane : 0);", "* ESR + (lane < ESR ? lane : 0);")
body = body.replace("if (lane < RD_ESR) asm volatile(\"ld.global.nc.u32 %0, [%1];\" : \"=r\"(er_) : \"l\"(escw)); }",
                    "if (lane < ESR) asm volatile(\"ld.global.nc.u32 %0, [%1];\" : \"=r\"(er_) : \"l\"(escw)); }")
body = body.replace("rnext = eidx < RD_ESR ? ", "rnext = eidx < ESR ? ")
old_hdr = "  constexpr bool OPD = OPT & 16;"
assert body.count(old_hdr) == 1
body = body.replace(old_hdr, old_hdr + "\n  constexpr int ESR = (OPT & (1 << 17)) ? 32 : RD_ESR;   // v341: PRK instance, 32 escape slots per warp")
old_strip = """  const int strip = (blockIdx.x / S) * RT * WR, rank = blockIdx.x % S;   // first of this CTA's WR RT strips
"""
assert body.count(old_strip) == 1
body = body.replace(old_strip, old_strip + """  if (!(F11 || FX || VEI) && rs < -1) {   // v341: router hi / lo strips decode with their own bases
    const int v_ = -rs - 2, rs0 = v_ & 0x1FF;
    if (strip >= rs0 + 16) base4 = (uint32_t)((v_ >> 17) & 0xFF) * 0x01010101u;
    else if (strip >= rs0) base4 = (uint32_t)((v_ >> 9) & 0xFF) * 0x01010101u;
  }
""")
old_st = """if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }"""
assert body.count(old_st) == 1
body = body.replace(old_st, """if (!(F11 || FX || VEI) && rs < 0) {   // v341: fp32 output (the PRK pooler + router)
      float* fo = reinterpret_cast<float*>(out);
      if (tok < m) { fo[(size_t)tok * N + row] = v.x; fo[(size_t)tok * N + row + 8] = v.z; }
      if (tok + 1 < m) { fo[(size_t)(tok + 1) * N + row] = v.y; fo[(size_t)(tok + 1) * N + row + 8] = v.w; }
      continue;
    }
    """ + old_st)
s = s[:a] + body + s[b:]
# rd_run: the PRK dispatch before the macro lists
rep("""  const int rs = (int)(base >> 8);   // F11: bytes per warp record block
#define RDL7(""", """  const int rs = (int)(base >> 8);   // F11: bytes per warp record block
  if ((base >> 40) & 1) {   // v341 PRK: pooler + router hi / lo strips, ESR 32, three bases, fp32 out
    TORCH_CHECK(MT == 2 && ST == 2 && WK == 4 && CS == 2 && RT == 1 && D9 == 49 && KB == 128 && out.scalar_type() == at::kFloat, "prk rd config");
    const int f32p = -2 - (int)(((base >> 24) & 0x1FF) | (((base >> 8) & 0xFF) << 9) | (((base >> 16) & 0xFF) << 17));
    auto kf = rd::kern<2, 2, 4, 2, 1, 1, 0, 1, 2, 16, (1 << 17)>;
    const int smem = (4 + 2 - 1) * 1 * 2 * 32 * 16 + 4 * 2 * 1 * 1536;
    if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
    cudaLaunchConfig_t lc = {}; lc.gridDim = dim3((unsigned)(strips * 2)); lc.blockDim = dim3(4 * 32);
    lc.dynamicSmemBytes = smem; lc.stream = st; cudaLaunchAttribute at[3];
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = 2; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
    at[1].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[1].val.programmaticStreamSerializationAllowed = 1;
    lc.attrs = at; lc.numAttrs = 2;
    if (g_uk_carve >= 0) { at[2].id = cudaLaunchAttributePreferredSharedMemoryCarveout; at[2].val.sharedMemCarveout = (unsigned)g_uk_carve; lc.numAttrs = 3; }
    cudaLaunchKernelEx(&lc, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, f32p);
    return;
  }
#define RDL7(""")
# Python
rep('_UKUNP = int(os.environ.get("MUSE_UKUNP", "11"))',
    '_UKUNP = int(os.environ.get("MUSE_UKUNP", "11"))\n_PRK = int(os.environ.get("MUSE_PRK", "1"))   # v341: bit 1 T 9..16 pooler + router in one rd launch\n_PRK_PREP = 0')
rep("""    if _UKUNP:
        _safe_prep(_uk_prepare, st, weights["unpooler"])
""", """    if _UKUNP:
        _safe_prep(_uk_prepare, st, weights["unpooler"])
    if _PRK or _PRK_PREP:   # v341
        _safe_prep(_uk_prepare_prk, st, weights["pooler"])
""")
rep("""def _uk_prepare(st, w):
""", """def _uk_prepare_prk(st, w):
    \"\"\"v341 PRK: [pooler 4096 | router hi 256 | router lo 256] in rd's perm units (WK 8), each part compressed with its own
    12-bit base, units and 32-slot escape plans concatenated in row order.\"\"\"
    dev = w.device
    rdu, rde, bases = [], [], []
    for M in (w.contiguous(), st["router_hi"].contiguous(), st["router_lo"].contiguous()):
        comp = _uk_compress_bf16(M)
        S, KB = comp["S"], comp["KB"]
        rows, cols, hb, lb = (comp[k].cpu() for k in ("rows", "cols", "hb", "lb"))
        KU = KB // 8
        rdu.append(comp["units"][:S].view(S, 1, 2, 4, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * 8, 1536))
        rde.append(_uk_plan_rd(S, KB, 4, 2, rows, cols, hb, lb, 1)[:, :, 0].to(dev))   # <= 32 records per warp (asserted)
        bases.append(comp["base"])
    st["prk_rd_units"] = torch.cat(rdu, 1).contiguous()
    st["prk_rd_esc"] = torch.cat(rde, 0).contiguous()
    st["prk_KB"] = KB
    st["prk_rd_base"] = bases[0] | (bases[1] << 8) | (bases[2] << 16) | ((D_EXPERT // 16) << 24) | (1 << 40)
    st["prk_out"] = torch.zeros((16, D_EXPERT + 2 * N_EXPERTS), dtype=torch.float32, device=dev)


def _uk_prepare(st, w):
""")
rep("""        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""",
    """        if _PRK and 8 < T <= 16 and "prk_rd_units" in st:   # v341
            po = st["prk_out"][:T]
            _uk_mod().rd_run(st["prk_rd_units"], h, po, st["prk_rd_esc"], st["prk_KB"], st["prk_rd_base"], 2, 2, 4, 2, 1, 49)
            p, logits = po, po[:, D_EXPERT:]
        else:
          ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""")
# moeprep calls at T <= 32 read p / logits with ldp D_EXPERT / ldl N_EXPERTS / lo_off 0: PRK needs 4608 / 4608 / 256
rep("""          ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,""",
    """          _prk = bool(_PRK and 8 < T <= 16 and "prk_rd_units" in st)
          ext.moeprep(p, D_EXPERT + 2 * N_EXPERTS if _prk else D_EXPERT, logits, D_EXPERT + 2 * N_EXPERTS if _prk else N_EXPERTS,
                      N_EXPERTS if _prk else 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,""")
rep('"muse_layer_v329_uk"', '"muse_layer_v342_uk"')
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()), "bytes")
