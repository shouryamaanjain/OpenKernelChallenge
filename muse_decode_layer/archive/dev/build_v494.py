"""v494 = v493 + PRD at T <= 16 on rd with the proj session's PDL / L2-prefetch prologue (experiment).
 - bf16_proj's dl_rd_pdl_patch (rd code bits 60-62 -> OPT 17-19: 1 = PDL launch, >= 2 = + cp.async.bulk.prefetch.L2 of
   2^(v-2) units per warp before LAYER_WAIT; only cs == 1 RDX launches; inert for existing words).
 - v393 PRD ported: rd::kern gets an FP32-output instantiation (typename OT), RDXF(2, 2, 8, 1, 16, 8388721 [+ v << 60])
   launched with PDL; the pooler + router hi / 2 + lo * 2^8 rows packed for rd (RD_ESR 32 build); moeprep sums hi / lo with
   the exact rescale (flag 16) at 1 < T <= 16; at T = 1 moe8's fused routing reads hi / lo (grid bit 58).
 - knobs: _PRD_MAXT (env MUSE_PRD_MAXT, default 0 = off; PRD for T <= min(16, value)), _PRDV (env MUSE_PRDV, default 3).
usage: python3 dev/build_v494.py SRC(v493) OUT"""
import sys, importlib.util

src, out = sys.argv[1], sys.argv[2]
spec = importlib.util.spec_from_file_location("pdlp", "/home/ubuntu/okc-work/muse_bf16_proj/scratch/dlpdl/dl_rd_pdl_patch.py")
pdlp = importlib.util.module_from_spec(spec); spec.loader.exec_module(pdlp)
s = open(src).read()
a = s.index('UK_SRC = r"""') + len('UK_SRC = r"""'); b = s.index('"""', a)
s = s[:a] + pdlp.patch_uk(s[a:b]) + s[b:]


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:110], n)
    s = s.replace(old, new)


# --- rd FP32 output (v393) ---
rep("""template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1>
__global__ void __launch_bounds__(WR * WK * 32, OB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
__nv_bfloat16* __restrict__ out, const uint32_t* __restrict__ esc,""",
    """DEV void sto(__nv_bfloat16* p, float v) { *p = __float2bfloat16_rn(v); }
DEV void sto(float* p, float v) { *p = v; }
template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1, typename OT = __nv_bfloat16>
__global__ void __launch_bounds__(WR * WK * 32, OB) kern(const uint8_t* __restrict__ w, const __nv_bfloat16* __restrict__ x,
OT* __restrict__ out, const uint32_t* __restrict__ esc,""")
rep("""if (tok < m) { out[(size_t)tok * N + row] = __float2bfloat16_rn(v.x); out[(size_t)tok * N + row + 8] = __float2bfloat16_rn(v.z); }
if (tok + 1 < m) { out[(size_t)(tok + 1) * N + row] = __float2bfloat16_rn(v.y); out[(size_t)(tok + 1) * N + row + 8] = __float2bfloat16_rn(v.w); }""",
    """if (tok < m) { sto(out + ((size_t)tok * N + row), v.x); sto(out + ((size_t)tok * N + row + 8), v.z); }
if (tok + 1 < m) { sto(out + ((size_t)(tok + 1) * N + row), v.y); sto(out + ((size_t)(tok + 1) * N + row + 8), v.w); }""")
rep("""const uint32_t b4 = (uint32_t)(base & 0xFF) * 0x01010101u;
const int rs = (int)(base >> 8);
#define RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc)""", """const uint32_t b4 = (uint32_t)(base & 0xFF) * 0x01010101u;
const int rs = (int)(base >> 8);
if (out.scalar_type() == at::kFloat) {
float* opf = (float*)out.data_ptr();
#define RDXF(mt, stg, wk, cs, kuc, code)                                                                              \\
if (MT == mt && ST == stg && WK == wk && CS == cs && RT == 1 && D9 == (code) &&                                    \\
((((code) >> 5) & 1) ? (KB % (cs * wk) == 0 && KB / (cs * wk) == kuc) : kuc == 0)) {                           \\
constexpr int wr_ = rd::code_wr(code), cp_ = rd::code_cp(code), opt_ = rd::code_opt(code);                       \\
static_assert(cs == 1, "rd f32: cs 1");                                                                          \\
auto kf = rd::kern<mt, stg, wk, cs, 1, (code) & 1, rd::code_xj(code), rd::code_ob(code, wk), cp_, kuc, opt_, wr_, float>; \\
const int smem = rd::smem_bytes(mt, wk, cs, 1, cp_, wr_, opt_) + ((opt_ & (2048 | 16384)) ? wk * wr_ * (2048 + rs) : 0); \\
TORCH_CHECK(strips % wr_ == 0, "rd: strips % WR");                                                               \\
if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);               \\
cudaLaunchConfig_t l0 = {}; l0.gridDim = dim3((unsigned)(strips / wr_)); l0.blockDim = dim3(wk * wr_ * 32);       \\
l0.dynamicSmemBytes = smem; l0.stream = st; cudaLaunchAttribute a0[1];                                           \\
a0[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a0[0].val.programmaticStreamSerializationAllowed = 1; \\
l0.attrs = a0; l0.numAttrs = 1; cudaLaunchKernelEx(&l0, kf, wp, xp, opf, ep, m, N, K, (int)KB, b4, rs); return; }
RDXF(2, 2, 8, 1, 16, 8388721)
RDXF(2, 2, 8, 1, 16, 3458764513828929649)
TORCH_CHECK(false, "rd: no FP32-output instantiation for this configuration");
}
#define RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc)""")
rep("#define RD_ESR 16\n", "#ifndef RD_ESR\n#define RD_ESR 16\n#endif\n")
# --- prepare: the pooler + router rd plan ---
rep("""def _uk_qkv(st, x, out):
""", """def _uk_prepare_pr(st, w):
    dev = w.device
    comp = _uk_compress_bf16(w.contiguous())
    S, KB = comp["S"], comp["KB"]
    rows, cols, hb, lb = (comp[k].cpu() for k in ("rows", "cols", "hb", "lb"))
    KU = KB // 8
    st["uk_pr_units"] = comp["units"][:S].view(S, 1, 1, 8, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * 8, 1536).contiguous()
    st["uk_pr_esc"] = _uk_plan_rd_ve(S, KB, 8, 1, rows, cols, hb, lb, 1, 32).to(dev)
    st["uk_pr_base"], st["uk_pr_KB"] = comp["base"], KB

def _uk_qkv(st, x, out):
""")
rep("""    if _QRD:
        _safe_prep(_uk_prepare_qkv, st, weights["qkv_gate"])
""", """    if _QRD:
        _safe_prep(_uk_prepare_qkv, st, weights["qkv_gate"])
    if _PRD_MAXT:
      try:
        _hi, _lo = st["pr"][D_EXPERT:D_EXPERT + N_EXPERTS].float(), st["pr"][D_EXPERT + N_EXPERTS:].float()
        _his, _los = (_hi * 0.5).to(torch.bfloat16), (_lo * 256.0).to(torch.bfloat16)
        assert torch.equal(_his.float() * 2.0, _hi) and torch.equal(_los.float() / 256.0, _lo), "router hi / 2, lo x 2^8 must be exact"
        _uk_prepare_pr(st, torch.cat([st["pr"][:D_EXPERT], _his, _los], 0))
        del _hi, _lo, _his, _los
      except Exception as e_:
        print("PRD off:", type(e_).__name__, e_, flush=True)
        st.pop("uk_pr_units", None)
""")
rep("""def _uk_mod():
    global _uk
    if _uk is None:""", """_uk32 = None

def _uk_mod32():
    global _uk32
    if _uk32 is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _uk32 = load_inline("muse_layer_v494_uk32", cpp_sources=UK_CPP, cuda_sources=UK_SRC, functions=["rd_run", "wq_run", "wqx_run", "uk_set_carve"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_ESR=32"], extra_ldflags=["-lcuda"], verbose=False)
    return _uk32

def _uk_mod():
    global _uk
    if _uk is None:""")
rep('"muse_layer_v388_uk"', '"muse_layer_v494_uk"')
rep("""((_uk_mod,) if (_UKUNP or _QRD) else ())""", """((_uk_mod,) if (_UKUNP or _QRD) else ()) + ((_uk_mod32,) if _PRD_MAXT else ())""")
# --- moeprep: exact hi * 2 + lo / 2^8 (flag 16) ---
rep("""lg[k] = lo_off ? __ldcg(lr) + __ldcg(lr + lo_off) : __ldcg(lr);""",
    """lg[k] = lo_off ? __ldcg(lr) * ((clear & 16) ? 2.f : 1.f) + __ldcg(lr + lo_off) * ((clear & 16) ? 0.00390625f : 1.f) : __ldcg(lr);""")
# --- moe8 fused routing: hi / lo logits (grid bit 58) ---
rep("int cxb;\n", "int cxb;\nint lghl;\n", 1)
rep("p.cxb = (int)((grid >> 53) & 0x1);\n", "p.cxb = (int)((grid >> 53) & 0x1);\np.lghl = (int)((grid >> 58) & 0x1);\n")
rep("for (int k = 0; k < 8; k++) lg[k] = __ldcg(p.lg + k * 32 + lane);",
    "for (int k = 0; k < 8; k++) lg[k] = p.lghl ? __ldcg(p.lg + k * 32 + lane) * 2.f + __ldcg(p.lg + 256 + k * 32 + lane) * 0.00390625f : __ldcg(p.lg + k * 32 + lane);")
rep("sc[k] = __fdividef(1.f, 1.f + __expf(-__ldcg(p.lg + k * 32 + lane) * 0.1767766952966369f));",
    "sc[k] = __fdividef(1.f, 1.f + __expf(-(p.lghl ? __ldcg(p.lg + k * 32 + lane) * 2.f + __ldcg(p.lg + 256 + k * 32 + lane) * 0.00390625f : __ldcg(p.lg + k * 32 + lane)) * 0.1767766952966369f));")
rep('"muse_layer_v384_m8"', '"muse_layer_v494_m8"')
# --- kernel_fn ---
rep("""    if T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""",
    """    prd = bool(_PRD_MAXT and T <= min(16, _PRD_MAXT) and "uk_pr_units" in st)
    if prd:
        pr = torch.empty((T, D_EXPERT + 2 * N_EXPERTS), device=dev, dtype=torch.float32)
        _uk_mod32().rd_run(st["uk_pr_units"], h, pr, st["uk_pr_esc"], st["uk_pr_KB"], st["uk_pr_base"], 2, 2, 8, 1, 1, 8388721 + (_PRDV << 60))
    elif T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""")
rep("""          else:
           ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,
                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0) | (32 if (_MP256 and T >= _MP256) else 0), rfl, 132)""",
    """          elif prd:
           ext.moeprep(pr, D_EXPERT + 2 * N_EXPERTS, pr[:, D_EXPERT:], D_EXPERT + 2 * N_EXPERTS, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,
                      16 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0) | (32 if (_MP256 and T >= _MP256) else 0), rfl, 132)
          else:
           ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h,
                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0) | (32 if (_MP256 and T >= _MP256) else 0), rfl, 132)""")
rep("""                        p if fr else _NOZERO[0], (logits if fr else (rfl if ert else _NOZERO[0])), st["router_bias"] if fr else _NOZERO[0],""",
    """                        (pr if prd else p) if fr else _NOZERO[0], ((pr[:, D_EXPERT:] if prd else logits) if fr else (rfl if ert else _NOZERO[0])), st["router_bias"] if fr else _NOZERO[0],""")
rep("""(_M8FASTR << 56)""", """(_M8FASTR << 56) | ((1 << 58) if prd else 0)""")
rep("""_A_HSU16 = int(os.environ.get("MUSE_A_HSU16", "0"))""",
    """_A_HSU16 = int(os.environ.get("MUSE_A_HSU16", "0"))
_PRD_MAXT = int(os.environ.get("MUSE_PRD_MAXT", "0"))   # v494: pooler + router on rd (FP32 out) for T <= min(16, this); 0 = wgemmc
_PRDV = int(os.environ.get("MUSE_PRDV", "3"))   # v494: rd PDL prologue (bf16_proj): 0 = PDL launch only, 3 = + 2 units L2 prefetch per warp""")
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s.encode()))
