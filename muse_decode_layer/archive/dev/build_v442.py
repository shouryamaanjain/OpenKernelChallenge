# v439-v442 GSP (gate split, T = 1 sliding): the qkv GEMV runs q / k / v rows only (rows 0..1279); the gate rows (1280..2303,
# 12.6 MB at 12 bits) stream in a second rd launch AFTER the attention in the stream (PDL attribute, triggers its own
# dependents at entry) so they overlap the latency-bound attention; the attention defers its gate staging + sigmoid until
# the gate GEMV's CTAs have signalled (poll right after the main loop); one extra gate-GEMV CTA waits for the attention's
# completion (keeps the o-proj's PDL chain) and resets the signal counter. rd flags travel in rs = base >> 8, bits 24-27.
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()
def rep(old, new, cnt=1):
    global s
    assert s.count(old) == cnt, (old[:100], s.count(old))
    s = s.replace(old, new)
# ---- rd kernel (UK module)
rep("template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1>\n",
    "__device__ int g_rd_sig[4];   // v439 (unused in v440)\ntemplate <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1>\n")
rep("constexpr bool AB_NOESC = (OPT & 1024) || F11 || ED || EH || FX || VE;\n",
    "constexpr bool AB_NOESC = (OPT & 1024) || F11 || ED || EH || FX || VE;\n"
    "constexpr bool GSPF = !(F11 || ED || F11R || FX || VEI);   // v439: rs carries GSP flags (bits 24-27) on these paths\n"
    "if constexpr (GSPF) {\n"
    "if ((rs >> 24) & 1) asm volatile(\"griddepcontrol.launch_dependents;\" ::: \"memory\");\n"
    "}\n")
rep("}\nRDT(4)\n}\ntemplate <int MT, int S, int WK>",
    "}\nif constexpr (GSPF) {\nif ((rs >> 25) & 1) __threadfence();   // v440: q / k / v visible before this grid's exit (the attention skips its PDL wait)\n}\nRDT(4)\n}\ntemplate <int MT, int S, int WK>")
old_l = ("if (cs == 1) { if (g_uk_carve < 0) { kf<<<strips / wr_, wk * wr_ * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; } "
         "cudaLaunchConfig_t l0 = {}; l0.gridDim = dim3((unsigned)(strips / wr_)); l0.blockDim = dim3(wk * wr_ * 32); l0.dynamicSmemBytes = smem; l0.stream = st; "
         "cudaLaunchAttribute a0[1]; a0[0].id = cudaLaunchAttributePreferredSharedMemoryCarveout; a0[0].val.sharedMemCarveout = (unsigned)g_uk_carve; "
         "l0.attrs = a0; l0.numAttrs = 1; cudaLaunchKernelEx(&l0, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; }")
new_l = ("if (cs == 1) { const bool gp_ = (rs >> 27) & 1; if (g_uk_carve < 0 && !gp_) { kf<<<strips / wr_, wk * wr_ * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4, rs); return; } "
         "cudaLaunchConfig_t l0 = {}; l0.gridDim = dim3((unsigned)(strips / wr_)); l0.blockDim = dim3(wk * wr_ * 32); l0.dynamicSmemBytes = smem; l0.stream = st; "
         "cudaLaunchAttribute a0[2]; int na_ = 0; if (g_uk_carve >= 0) { a0[na_].id = cudaLaunchAttributePreferredSharedMemoryCarveout; a0[na_].val.sharedMemCarveout = (unsigned)g_uk_carve; na_++; } "
         "if (gp_) { a0[na_].id = cudaLaunchAttributeProgrammaticStreamSerialization; a0[na_].val.programmaticStreamSerializationAllowed = 1; na_++; } "
         "l0.attrs = a0; l0.numAttrs = na_; { const cudaError_t e_ = cudaLaunchKernelEx(&l0, kf, wp, xp, op, ep, m, N, K, (int)KB, b4, rs); TORCH_CHECK(e_ == cudaSuccess, \"rd launch: \", cudaGetErrorString(e_)); } return; }")
rep(old_l, new_l, 1)
rep("void uk_set_carve(int64_t c) { g_uk_carve = (int)c; }",
    "void uk_set_carve(int64_t c) { g_uk_carve = (int)c; }\nint64_t uk_sig_ptr() { void* p_ = nullptr; cudaGetSymbolAddress(&p_, rd::g_rd_sig); return (int64_t)p_; }")
rep("void uk_set_carve(int64_t c);\n", "void uk_set_carve(int64_t c);\nint64_t uk_sig_ptr();\n")
rep('functions=["rd_run", "wq_run", "wqx_run", "uk_set_carve"]', 'functions=["rd_run", "wq_run", "wqx_run", "uk_set_carve", "uk_sig_ptr"]')
# ---- attention kernel (ATTN module)
rep("int sortn;\nint hsu;\nint bshift;\n};", "int sortn;\nint hsu;\nint bshift;\nconst int* gsig;\nint gtarget;\n};")
rep("for (int k = tid; k < nmine * 8; k += NTHR)\nqkv_stage_sync(smem_u32(gs + k * 16), p, grow + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);",
    "if (!p.gsig)\nfor (int k = tid; k < nmine * 8; k += NTHR)\nqkv_stage_sync(smem_u32(gs + k * 16), p, grow + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);")
rep("for (int k = tid; k < nmine * 32; k += NTHR) {", "if (!p.gsig) for (int k = tid; k < nmine * 32; k += NTHR) {")
rep("cluster_wait();\nconst uint32_t rx_base = smem_u32(RX), bar_base = smem_u32(rxbar);",
    "if (p.gsig) {   // v440 GSP: gate rows from the gate GEMV (this grid's PDL predecessor)\n"
    "asm volatile(\"griddepcontrol.wait;\" ::: \"memory\");\n"
    "__syncthreads();\n"
    "const size_t grow2 = (size_t)tok0 * p.qkv_stride + (p.qkv_stride - p.Hq * 64) + grp * 16 * 64;\n"
    "for (int k = tid; k < nmine * 8; k += NTHR) qkv_stage_sync(smem_u32(gs + k * 16), p, grow2 + orow(rank + C * (k >> 3)) * 64 + (k & 7) * 8);\n"
    "__syncthreads();\n"
    "for (int k = tid; k < nmine * 32; k += NTHR) {\n"
    "const float2 gf = __bfloat1622float2(reinterpret_cast<const __nv_bfloat162*>(gs)[k]);\n"
    "reinterpret_cast<__half2*>(gs)[k] = __floats2half2_rn(rcp_approx(1.f + ex2(-1.4426950408889634f * gf.x)), rcp_approx(1.f + ex2(-1.4426950408889634f * gf.y)));\n"
    "}\n"
    "__syncthreads();\n"
    "}\n"
    "cluster_wait();\nconst uint32_t rx_base = smem_u32(RX), bar_base = smem_u32(rxbar);")
rep("""if (p.ltrig == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
asm volatile("griddepcontrol.wait;" ::: "memory");
if (p.ltrig == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
{
const size_t qrow = tok0 * p.qkv_stride;""", """if (p.ltrig == 1) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
if (!p.gsig) asm volatile("griddepcontrol.wait;" ::: "memory");   // v440 GSP: the q / k / v grid has exited (fenced) before the gate grid started
if (p.ltrig == 2) asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
{
const size_t qrow = tok0 * p.qkv_stride;""")
rep("p.ltrig = (pt_prefetch >> 20) & (L == 1 ? 3 : 7);",
    "p.ltrig = (pt_prefetch >> 20) & (L == 1 ? 3 : 7);\np.gsig = reinterpret_cast<const int*>(g_attn_gsig); p.gtarget = g_attn_gtarget;")
rep("void attn_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,\ntorch::Tensor k_cache,",
    "static int64_t g_attn_gsig = 0;\nstatic int g_attn_gtarget = 0;\nvoid attn_set_gsig(int64_t ptr, int64_t tgt) { g_attn_gsig = ptr; g_attn_gtarget = (int)tgt; }\n"
    "void attn_run(torch::Tensor qkv, torch::Tensor seq_lens, torch::Tensor page_table, torch::Tensor cache_loc,\ntorch::Tensor k_cache,")
rep('ATTN_CPP = """\n', 'ATTN_CPP = """\nvoid attn_set_gsig(int64_t ptr, int64_t tgt);\n')
rep('cuda_sources=ATTN_SRC, functions=["attn_run"]', 'cuda_sources=ATTN_SRC, functions=["attn_run", "attn_set_gsig"]')
# ---- host / python
rep("""        _safe_prep(_uk_prepare_qkv, st, weights["qkv_gate"])""",
    """        _safe_prep(_uk_prepare_qkv, st, weights["qkv_gate"])
        if _GSP and "uk_q8_units" in st:   # v439: separate q / k / v and gate row tables (T = 1)
            for nm_, sl_ in (("qa", slice(0, 1280)), ("qg", slice(1280, QKV_N))):
                _st2 = {}
                _uk_prepare_qkv(_st2, weights["qkv_gate"][sl_].contiguous())
                st[f"uk_{nm_}8_units"], st[f"uk_{nm_}8_esc"], st[f"uk_{nm_}_KB"], st[f"uk_{nm_}_base"] = _st2["uk_q8_units"], _st2["uk_q8_esc"], _st2["uk_q_KB"], _st2["uk_q_base"]
                st[f"uk_{nm_}16_units"], st[f"uk_{nm_}16_esc"] = _st2["uk_q16_units"], _st2["uk_q16_esc"]""")
rep("""        elif _QRD and T <= 16 and "uk_q8_units" in st:
            _uk_mod().uk_set_carve(_QCARVE)
            _uk_qkv(st, data["attn_input"], qkv_bf)
            _uk_mod().uk_set_carve(-1)""",
    """        elif gsp:
            gb_ = 16 if _GSPB == 16 else 8
            MT_, ST_, WK_, CS_, code_ = _QRD_CFG[gb_]
            if _QLEAN and gb_ == 8:
                code_ |= 1 << 53
            _uk_mod().uk_set_carve(_QCARVE)
            _uk_mod().rd_run(st[f"uk_qa{gb_}_units"], data["attn_input"], qkv_bf[:, :1280], st[f"uk_qa{gb_}_esc"], st["uk_qa_KB"], st["uk_qa_base"] | (2 << 32), MT_, ST_, WK_, CS_, 1, code_)
            _uk_mod().rd_run(st[f"uk_qg{gb_}_units"], data["attn_input"], qkv_bf[:, 1280:], st[f"uk_qg{gb_}_esc"], st["uk_qg_KB"], st["uk_qg_base"] | (8 << 32), MT_, ST_, WK_, CS_, 1, code_)
            _uk_mod().uk_set_carve(-1)
        elif _QRD and T <= 16 and "uk_q8_units" in st:
            _uk_mod().uk_set_carve(_QCARVE)
            _uk_qkv(st, data["attn_input"], qkv_bf)
            _uk_mod().uk_set_carve(-1)""")
rep("""        qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
        qz = None
        if (_QWC and T <= 8)""", """        qkv_bf = torch.empty((T, QKV_N), device=dev, dtype=torch.bfloat16)
        qz = None
        gsp = bool(_GSP and T == 1 and window and _QRD and "uk_qa8_units" in st and not (_QWC and T <= 8))
        if (_QWC and T <= 8)""")
rep("""    else:
     _attn_mod().attn_run(qkv_bf, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],""",
    """    else:
     if gsp:
         _attn_mod().attn_set_gsig(1, 0)
     _attn_mod().attn_run(qkv_bf, data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"], data["v_cache"],""")
rep("""                         | (4194304 if oneh else 0) | lce, cfg["sm_scale"] * cfg["qk_scale_factor"])
    if T <= GEMV_MAX_T:""", """                         | (4194304 if oneh else 0) | lce, cfg["sm_scale"] * cfg["qk_scale_factor"])
     if gsp:
         _attn_mod().attn_set_gsig(0, 0)
    if T <= GEMV_MAX_T:""")
rep('_UZK = int(os.environ.get("MUSE_UZK", "0"))', '_GSP = int(os.environ.get("MUSE_GSP", "0"))   # v439: T = 1 sliding gate split\n_GSPB = int(os.environ.get("MUSE_GSPB", "8"))   # v442: rd config bucket for the split GEMVs (16 = MT 2 / CS 4)\n_UZK = int(os.environ.get("MUSE_UZK", "0"))')
open(out, "w").write(s)
print(out, len(s.encode()))
