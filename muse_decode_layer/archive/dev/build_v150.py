"""v150 = v149 + muse_bf16_proj's unpooler kernels for 8 < T <= 32 (their H200 picks: rd (MT 2, ST 2, WK 4, CS 1,
code 49) for m <= 16, wq (NT 32, NWG 1, CL 1, WS 16, XS 8, DP 1, KQ 4, SO 1) for m <= 32), embedded with their
LAYER_WAIT / LAYER_TRIGGER hooks as griddepcontrol.wait / launch_dependents and launched with programmatic stream
serialization (PDL); their outputs are bf16 [T, 8192], read by bnd4 through a new BF16 path (no zero-at-rest clearing).
Packers copied from their sub_v68.py (compress_bf16 / compress_nat / plan_rd / plan_wq / wg_units / wq_stream).
python build_v150.py [base] [out] [tag]    (knob: _UKUNP, 0 = our wgemmc)"""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
P = "/home/ubuntu/okc-work/muse_bf16_proj/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v149.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v150.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v150"
s = open(SRC).read()
rd = open(P + "src/rd.cu").read()
wq = open(P + "src/wq.cu").read()
sub68 = open(P + "sub_v68.py").read()


def rep(t, old, new, cnt=1):
    assert t.count(old) == cnt, (t.count(old), old[:140])
    return t.replace(old, new)


# ---------------------------------------------------------------- CUDA: their kernels, PDL launches, one config each
rd = rep(rd, "    if (cs == 1) { kf<<<strips / rt, wk * 32, smem, st>>>(wp, xp, op, ep, m, N, K, (int)KB, b4); return; }           \\\n",
         "    if (cs == 1) { cudaLaunchConfig_t l1 = {}; l1.gridDim = dim3((unsigned)(strips / rt)); l1.blockDim = dim3(wk * 32); \\\n"
         "      l1.dynamicSmemBytes = smem; l1.stream = st; cudaLaunchAttribute a1[1];                                          \\\n"
         "      a1[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; a1[0].val.programmaticStreamSerializationAllowed = 1; \\\n"
         "      l1.attrs = a1; l1.numAttrs = 1; cudaLaunchKernelEx(&l1, kf, wp, xp, op, ep, m, N, K, (int)KB, b4); return; }   \\\n")
wq = rep(wq, """    cudaLaunchAttribute at[1];                                                                                        \\
    at[0].id = cudaLaunchAttributeClusterDimension; at[0].val.clusterDim.x = cl * ((dp % 80) >= 40 ? 2 : 1);         \\
    at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;                                                           \\
    cfg.attrs = at; cfg.numAttrs = cl * ((dp % 80) >= 40 ? 2 : 1) > 1 ? 1 : 0;                                        \\
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap);                                                      \\""",
         """    cudaLaunchAttribute at[2];                                                                                        \\
    at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization; at[0].val.programmaticStreamSerializationAllowed = 1; \\
    at[1].id = cudaLaunchAttributeClusterDimension; at[1].val.clusterDim.x = cl * ((dp % 80) >= 40 ? 2 : 1);         \\
    at[1].val.clusterDim.y = 1; at[1].val.clusterDim.z = 1;                                                           \\
    cfg.attrs = at; cfg.numAttrs = cl * ((dp % 80) >= 40 ? 2 : 1) > 1 ? 2 : 1;                                        \\
    cudaError_t e = cudaLaunchKernelEx(&cfg, kf, xmap, p, omap);                                                      \\""")
# rr_run / rrb_run / rrt_run (router kernels in rd.cu) are not needed: cut rd.cu after rd_run
rd = rd[:rd.index("\n// router: w = stream-ordered hi/lo units")] + "\n"
UK_SRC = """// muse_bf16_proj kernels (src/rd.cu, src/wq.cu, their Oct 26 versions with layer hooks), as the layer's unpooler for
// 8 < T <= 32; hooks = PDL wait / trigger. One instantiation each (their H200 tuner picks).
#define LAYER_WAIT() asm volatile("griddepcontrol.wait;" ::: "memory")
#define LAYER_TRIGGER() asm volatile("griddepcontrol.launch_dependents;" ::: "memory")
#define RD_ER4 1
#define RD_ESR 16
#define D9_LAYOUT 1
#define RD_XLIST RDKC(2, 2, 4, 1, 2, 16)
#define WQ_LIST(X) X(32, 1, 1, 16, 8, 1, 4)
""" + rd + "\n" + wq
assert '"""' not in UK_SRC
UK_CPP = """
void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);
void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base,
            int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl_dp);
"""


# ---------------------------------------------------------------- Python: their packers, prefixed
def grab(name):
    i = sub68.index("\ndef " + name + "(") + 1
    j = i
    while True:   # next top-level statement
        j = sub68.index("\n", j + 1)
        if j + 1 >= len(sub68) or (sub68[j + 1] not in " \n#" and not sub68.startswith("\n", j + 1)):
            break
    return sub68[i:j + 1]


NAMES = ["_d9", "decode_units", "compress_bf16", "perm_lane_elem", "_records", "plan_rd", "_knat", "compress_nat",
         "nat_lane_elem", "wg_units", "wq_stream", "plan_wq"]
py = "\n\n".join(grab(n) for n in NAMES)
for n in NAMES:
    py = re.sub(r"(?<![\w.])" + n + r"\(", "_uk_" + n + "(", py)
    py = re.sub(r"(?<![\w.])" + n + r"\b(?!\()", "_uk_" + n, py)   # bare references (e.g. lane_elem defaults)
UK_PY = '''

# ---- muse_bf16_proj unpooler kernels for 8 < T <= 32 (rd m <= 16, wq m <= 32): source, module, packers (theirs)
UK_SRC = r"""''' + UK_SRC + '''"""
UK_CPP = """''' + UK_CPP + '''"""
_uk = None


def _uk_mod():
    global _uk
    if _uk is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _uk = load_inline("muse_layer_''' + TAG + '''_uk", cpp_sources=UK_CPP, cuda_sources=UK_SRC, functions=["rd_run", "wq_run"],
                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
    return _uk


''' + py + '''

def _uk_prepare(st, w):
    """The unpooler [8192, 4096] in their rd (perm, stream order) and wq (natural, wg units, stream order) formats."""
    dev = w.device
    comp = _uk_compress_bf16(w.contiguous())
    S, KB = comp["S"], comp["KB"]
    rows, cols, hb, lb = (comp[k].cpu() for k in ("rows", "cols", "hb", "lb"))
    WK, CS, WR = 4, 1, 1
    KU = KB // CS // WK
    st["uk_rd_units"] = comp["units"][:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
    pr_ = _uk_plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR)[:, :, 0]
    assert bool((pr_[:, 16:] == -1).all()), "rd: more than 16 escape records in a warp"
    st["uk_rd_esc"] = pr_[:, :16].contiguous().to(dev)
    cn = _uk_compress_nat(w.contiguous())
    assert cn["base"] == comp["base"]
    st["uk_wq_units"] = _uk_wq_stream(_uk_wg_units(cn["units"], 1), KB, 1)
    st["uk_wq_esc"] = _uk_plan_wq(S, KB, 1, 1, comp["rows"], comp["cols"], comp["hb"], 4).to(dev)
    st["uk_base"], st["uk_KB"] = comp["base"], KB
    st["uk_dbg"] = torch.zeros(0, dtype=torch.int64, device=dev)
    st["uk_out"] = torch.empty((32, HIDDEN), dtype=torch.bfloat16, device=dev)


def _uk_unp(st, x, out):
    m = x.shape[0]
    if m <= 16:
        _uk_mod().rd_run(st["uk_rd_units"], x, out, st["uk_rd_esc"], st["uk_KB"], st["uk_base"], 2, 2, 4, 1, 1, 49)
    else:
        _uk_mod().wq_run(st["uk_wq_units"], x, out, st["uk_wq_esc"], st["uk_KB"], st["uk_base"], 32, 1, 1, 16, 8, st["uk_dbg"],
                         (1 << 16) | (4 << 20) | (1 << 24))
'''
i = s.index("\n\ndef _unpermute_quads(")
s = s[:i] + UK_PY + s[i:]

# ---------------------------------------------------------------- bnd4: BF16 b rows (no discard / zeroing for them)
s = rep(s, """template <int TPC>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(256) bnd4_kernel(
        float* b, int nb,""", """template <int TPC, bool BF = false>
__global__ void __cluster_dims__(4, 1, 1) __launch_bounds__(256) bnd4_kernel(
        float* b, int nb,""")
s = rep(s, """        if (t0 + j < T && hb) {
            ld8cg(bv[j], b + (size_t)(t0 + j) * nb + e);""", """        if (t0 + j < T && hb) {
            if constexpr (BF) {   // bf16 b rows (8 values = 16 bytes)
                const uint4 u = __ldcg(reinterpret_cast<const uint4*>(reinterpret_cast<const __nv_bfloat16*>(b) + (size_t)(t0 + j) * nb + e));
                const uint32_t uw[4] = {u.x, u.y, u.z, u.w};
                #pragma unroll
                for (int k = 0; k < 4; k++) { const float2 f2 = __bfloat1622float2(*reinterpret_cast<const __nv_bfloat162*>(&uw[k])); bv[j][2 * k] = f2.x; bv[j][2 * k + 1] = f2.y; }
            } else {
                ld8cg(bv[j], b + (size_t)(t0 + j) * nb + e);
            }""")
s = rep(s, """    if (disc == 1 && hb && (tid & 3) == 0) {""", """    if (BF) {
    } else if (disc == 1 && hb && (tid & 3) == 0) {""")
# host: dispatch on b's dtype
old_host = s[s.index("void bnd4(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta,\n          torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc) {\n    const int T = s.size(0);\n    const int tpc = T >= 128"):]
old_host = old_host[:old_host.index("\n}\n") + 3]
new_host = old_host.replace("const int zn4 = (int)(zb.numel() / 4), nb = (int)b.size(1);",
                            "const int zn4 = (int)(zb.numel() / 4), nb = (int)b.size(1);\n    const bool bfb = b.scalar_type() == at::kBFloat16;\n    float* bp = (float*)b.data_ptr();")
for t in ("4", "2", "1"):
    new_host = new_host.replace(f"launch_pdl(bnd4_kernel<{t}>, grid, dim3(256), 0, st, b.data_ptr<float>(),",
                                f"launch_pdl(bfb ? bnd4_kernel<{t}, true> : bnd4_kernel<{t}, false>, grid, dim3(256), 0, st, bp,")
assert new_host.count("bfb ? bnd4_kernel") == 3
s = s.replace(old_host, new_host)

# ---------------------------------------------------------------- prepare + kernel_fn
s = rep(s, "    _lt_tune(st, dev)\n    return st\n", "    if _UKUNP:\n        _uk_prepare(st, weights[\"unpooler\"])\n    _lt_tune(st, dev)\n    return st\n")
s = rep(s, "\ndef kernel_fn(data, st):\n", "\n_UKUNP = 3   # 8 < T <= 32: the unpooler on muse_bf16_proj's kernels, bf16 out: bit 0 rd for T <= 16, bit 1 wq for 16 < T <= 32\n\ndef kernel_fn(data, st):\n")
s = rep(s, """    elif T <= GEMV_MAX_T:
        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)""", """    elif T <= GEMV_MAX_T and (_UKUNP & (1 if T <= 16 else 2)) and "uk_rd_units" in st:
        f = st["uk_out"][:T]
        _uk_unp(st, moe, f)
    elif T <= GEMV_MAX_T:
        ext.wgemmc(*st["unp_c"], moe, f, f, nf, nf, 1, _NOZERO[0], _PREW)""")
s = rep(s, """    elif T <= GEMV_MAX_T:
        ext.bnd4(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 2)""",
        """    elif T <= GEMV_MAX_T:
        ext.bnd4(f, st["g_postffn"], 1, s1, st["a2"], st["b2"], st["g_next"], s2, hid, 1e-8, 1e-5, ws0, 0 if f.dtype == torch.bfloat16 else 2)""")
# compile the uk module in parallel with the others during prepare
s = rep(s, "    ths = [threading.Thread(target=run, args=(f,)) for f in (_load, _attn_mod, _moe_mod, _proj_mod)]",
        "    ths = [threading.Thread(target=run, args=(f,)) for f in (_load, _attn_mod, _moe_mod, _proj_mod) + ((_uk_mod,) if _UKUNP else ())]")
m = None
s = re.sub(r'"muse_layer_v\d+(_attn|_moe)?"', lambda mm: f'"muse_layer_{TAG}{mm.group(1) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s), "parallel-compile list:", m.group(0) if m else None)
