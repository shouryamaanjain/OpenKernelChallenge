"""v393 = v391 + PRD (knob _PRD, default 1): at 8 < T <= 16 the pooler + router (4608 x 8192: pooler, router hi, router lo)
runs on our copy of muse_bf16_proj's rd kernel with an FP32-output instantiation (their f32out patch ported: rd::kern
gets `typename OT`, bf16 stores go through sto()), config (MT 2, ST 2, WK 8, CS 1, KUC 16, code 8388721 = VE | 113, from
their RD_F32_XLIST), launched with PDL; moeprep sums the router hi / lo FP32 rows (lo_off path) as at T > 32.
usage: python dev/build_v393.py SRC(v391) OUT"""
import sys
src, out = sys.argv[1], sys.argv[2]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:100], n)
    s = s.replace(old, new)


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
# rd_run: FP32 out dispatch (PDL launch), before the bf16 instantiation lists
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
TORCH_CHECK(false, "rd: no FP32-output instantiation for this configuration");
}
#define RDL7(mt, stg, wk, cs, rt, d9, xj, ob, cp, kuc)""")
# prepare: the pooler + router rd plan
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
""", cnt=1)
rep("""    if _QRD:
""", """    if _PRD:
        _uk_prepare_pr(st, st["pr"])
    if _QRD:
""")
# kernel_fn: pooler on rd at 8 < T <= 16, moeprep on the FP32 rows with the router hi / lo sum
rep("""    if T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""",
    """    prd = bool(_PRD and 8 < T <= 16 and "uk_pr_units" in st)
    if prd:
        pr = torch.empty((T, D_EXPERT + 2 * N_EXPERTS), device=dev, dtype=torch.float32)
        _uk_mod32().rd_run(st["uk_pr_units"], h, pr, st["uk_pr_esc"], st["uk_pr_KB"], st["uk_pr_base"], 2, 2, 8, 1, 1, 8388721)
    elif T <= GEMV_MAX_T:
        ext.wgemmc(*st["pr_c"], h, p, logits, D_EXPERT + 2 * N_EXPERTS, D_EXPERT, N_EXPERTS, _NOZERO[0],""")
rep("""        elif True:
          fr = bool(_M8FR and _MOE8 and T == 1 and T <= _MOE8_MAXT and ucz and not ert)
          if fr:""", """        elif True:
          fr = bool(_M8FR and _MOE8 and T == 1 and T <= _MOE8_MAXT and ucz and not ert)
          if prd:
              ext.moeprep(pr, D_EXPERT + 2 * N_EXPERTS, pr[:, D_EXPERT:], D_EXPERT + 2 * N_EXPERTS, N_EXPERTS, st["router_bias"], st["g_preexp"],
                          pn, ids, wts, T, 1, h, 4 | (_MPETRIGS << 1), st["nozi"], 0)
          elif fr:""")

rep("""lg[k] = lo_off ? __ldcg(lr) + __ldcg(lr + lo_off) : __ldcg(lr);""",
    """lg[k] = lo_off ? __ldcg(lr) * ((clear & 16) ? 2.f : 1.f) + __ldcg(lr + lo_off) * ((clear & 16) ? 0.00390625f : 1.f) : __ldcg(lr);""", cnt=1)
rep("""    if _PRD:
        _uk_prepare_pr(st, st["pr"])""", """    if _PRD:
      try:
        _hi, _lo = st["pr"][D_EXPERT:D_EXPERT + N_EXPERTS].float(), st["pr"][D_EXPERT + N_EXPERTS:].float()
        _his, _los = (_hi * 0.5).to(torch.bfloat16), (_lo * 256.0).to(torch.bfloat16)
        assert torch.equal(_his.float() * 2.0, _hi) and torch.equal(_los.float() / 256.0, _lo), "router hi / 2, lo x 2^8 must be exact"
        _uk_prepare_pr(st, torch.cat([st["pr"][:D_EXPERT], _his, _los], 0))
        del _hi, _lo, _his, _los
      except AssertionError as e_:
        print("PRD off:", e_, flush=True)
        st.pop("uk_pr_units", None)""")
rep("""                          pn, ids, wts, T, 1, h, 4 | (_MPETRIGS << 1), st["nozi"], 0)""",
    """                          pn, ids, wts, T, 1, h, 4 | 16 | (_MPETRIGS << 1), st["nozi"], 0)""")

rep("#define RD_ESR 16\n", "#ifndef RD_ESR\n#define RD_ESR 16\n#endif\n")
rep("""def _uk_mod():
    global _uk
    if _uk is None:""", """_uk32 = None

def _uk_mod32():
    global _uk32
    if _uk32 is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _uk32 = load_inline("muse_layer_v393_uk32", cpp_sources=UK_CPP, cuda_sources=UK_SRC, functions=["rd_run", "wq_run", "wqx_run", "uk_set_carve"],
                            extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_ESR=32"], extra_ldflags=["-lcuda"], verbose=False)
    return _uk32

def _uk_mod():
    global _uk
    if _uk is None:""")
rep("""((_uk_mod,) if (_UKUNP or _QRD) else ())""", """((_uk_mod,) if (_UKUNP or _QRD) else ()) + ((_uk_mod32,) if _PRD else ())""")
rep("_OGRID8 = int(os.environ.get(\"MUSE_OGRID8\", \"132\"))   # v391: 1 < T <= 8 sliding o-proj grid\n",
    "_OGRID8 = int(os.environ.get(\"MUSE_OGRID8\", \"132\"))   # v391: 1 < T <= 8 sliding o-proj grid\n"
    "_PRD = int(os.environ.get(\"MUSE_PRD\", \"1\"))   # v393: 8 < T <= 16 pooler + router on rd (FP32 out)\n")
s = s.replace('"muse_layer_v388_uk"', '"muse_layer_v393_uk"')
open(out, "w").write(s)
compile(s, out, "exec")
print("wrote", out, len(s))
