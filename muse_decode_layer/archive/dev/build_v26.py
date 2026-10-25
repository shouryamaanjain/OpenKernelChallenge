"""Build sub_v26.py: sub_v22.py with the MoE section replaced by the muse_moe_w4a16 session's persistent
moe kernel (dev/sib_moe.py: routing schedule, W13, W2 and the weighted post-norm combine in one kernel),
fed by a new moeprep kernel (pre-expert RMSNorm -> bf16 rows, top-8 routing per token).
usage: python dev/build_v26.py [sib_src] [out]"""
import re, sys

SRC = "/home/ubuntu/okc-work/muse_decode_layer/sub_v22.py"
SIB = sys.argv[1] if len(sys.argv) > 1 else "/home/ubuntu/okc-work/muse_decode_layer/dev/sib_moe.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else "/home/ubuntu/okc-work/muse_decode_layer/sub_v26.py"
TAG = "v26"

s = open(SRC).read()
sib = open(SIB).read()


def between(text, start, end):
    i = text.index(start) + len(start)
    j = text.index(end, i)
    return text[i:j]


def sub1(text, old, new):
    assert text.count(old) == 1, (text.count(old), old[:80])
    return text.replace(old, new)


# ---------------- the sibling moe kernel, adapted ----------------
moe = between(sib, 'CUDA_SRC = r"""', '"""\n')
moe = sub1(moe, "  int M, local_start;\n", "  int M, local_start;\n  const int* ls_ptr;          // device local_start (layer input)\n")
moe = sub1(moe, """  if (tid == 0) { S.rr = p.rr; S.wtr = 0; }
  __syncthreads();
""", """  if (tid == 0) { S.rr = p.rr; S.wtr = 0; }
  __syncthreads();
  // PDL: everything below reads the previous kernel's outputs (pn, ids, wts)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const int lstart = __ldg(p.ls_ptr);
""")
moe = sub1(moe, "__ldg(p.ids + i) - p.local_start", "__ldg(p.ids + i) - lstart")
moe = sub1(moe, "torch::Tensor topw, int64_t local_start, torch::Tensor w1,", "torch::Tensor topw, torch::Tensor ls, torch::Tensor w1,")
moe = sub1(moe, "  p.local_start = (int)local_start;\n", "  p.local_start = 0;\n  p.ls_ptr = ls.data_ptr<int>();\n")
moe = sub1(moe, "  moe_kernel<<<(int)grid, NTHREADS, SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(p);\n", """  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((int)grid); cfg.blockDim = dim3(NTHREADS); cfg.dynamicSmemBytes = SMEM_BYTES;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  static int nopdl = -1;
  if (nopdl < 0) { const char* v = getenv("MUSE_NOPDL"); nopdl = (v && v[0] == '1') ? 1 : 0; }
  cfg.attrs = attr; cfg.numAttrs = nopdl ? 0 : 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, moe_kernel, p);
  TORCH_CHECK(e == cudaSuccess, "moe launch: ", cudaGetErrorString(e));
""")
moe_cpp = between(sib, 'CPP_SRC = """', '"""\n')
moe_cpp = sub1(moe_cpp, "torch::Tensor topw, int64_t local_start, torch::Tensor w1,", "torch::Tensor topw, torch::Tensor ls, torch::Tensor w1,")
# repack helpers (renamed)
helpers = sib[sib.index("def _e5m3(sf_abs):"):sib.index("def prepare(weights: Weights):")]
helpers = helpers.replace("def _e5m3(", "def _sib_e5m3(").replace("_e5m3(sfv", "_sib_e5m3(sfv")
helpers = helpers.replace("def _place(", "def _sib_place(").replace("_place(codes", "_sib_place(codes")
helpers = helpers.replace("def _repack(", "def _sib_repack(")
assert "_e5m3(" not in helpers.replace("_sib_e5m3(", "")

# ---------------- moeprep kernel in the main extension ----------------
MOEPREP = r'''
// MoE input prep. CTAs [0, T): pn[t] = bf16(rms(p[t]) * gain), row-major. CTAs [T, T + ceil(T/16)): one warp per
// token: sigmoid(logit * m), top-8 of (score + bias), weights = score / sum.
__global__ void __launch_bounds__(512) moeprep_kernel(const float* __restrict__ p, int ldp, const float* __restrict__ logits,
        int ldl, int lo_off, const float* __restrict__ bias, const float* __restrict__ gain, __nv_bfloat16* __restrict__ pn,
        int* __restrict__ ids, float* __restrict__ wts, int T) {
    PDL_WAIT(); PDL_TRIGGER();
    __shared__ float sh[32];
    const int tid = threadIdx.x;
    if ((int)blockIdx.x < T) {
        const int t = blockIdx.x, i0 = tid * 8;
        float v[8];
        const float* pr = p + (size_t)t * ldp + i0;
        *(float4*)&v[0] = *(const float4*)pr; *(float4*)&v[4] = *(const float4*)(pr + 4);
        float ss = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) ss += v[k] * v[k];
        const float r = rsqrtf(block_sum(ss, sh) * (1.f / 4096.f) + 1e-5f);
        __align__(16) __nv_bfloat162 hv[4];
        #pragma unroll
        for (int k = 0; k < 4; k++)
            hv[k] = __floats2bfloat162_rn(v[2 * k] * r * gain[i0 + 2 * k], v[2 * k + 1] * r * gain[i0 + 2 * k + 1]);
        *(uint4*)(pn + (size_t)t * 4096 + i0) = *(uint4*)hv;
        return;
    }
    const int lane = tid & 31, gw = ((int)blockIdx.x - T) * 16 + (tid >> 5);
    if (gw >= T) return;
    float sc[8], bs[8];
    #pragma unroll
    for (int k = 0; k < 8; k++) {
        const int e = k * 32 + lane;
        const float* lr = logits + (size_t)gw * ldl + e;
        const float l = (lo_off ? lr[0] + lr[lo_off] : lr[0]) * 0.1767766952966369f;
        sc[k] = 1.f / (1.f + expf(-l));
        bs[k] = sc[k] + bias[e];
    }
    float sel_s[8]; int sel_e[8];
    float tot = 0.f;
    #pragma unroll
    for (int r = 0; r < 8; r++) {
        float best = -1e30f; int be = 1 << 30;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            const int e = k * 32 + lane;
            if (bs[k] > best || (bs[k] == best && e < be)) { best = bs[k]; be = e; }
        }
        #pragma unroll
        for (int o = 16; o > 0; o >>= 1) {
            const float ob = __shfl_xor_sync(0xffffffffu, best, o);
            const int oe = __shfl_xor_sync(0xffffffffu, be, o);
            if (ob > best || (ob == best && oe < be)) { best = ob; be = oe; }
        }
        float sv = 0.f;
        #pragma unroll
        for (int k = 0; k < 8; k++) {
            if (k * 32 + lane == be) { sv = sc[k]; bs[k] = -1e30f; }
        }
        sv = __shfl_sync(0xffffffffu, sv, be & 31);
        sel_s[r] = sv; sel_e[r] = be; tot += sv;
    }
    if (lane < 8) {
        float sv = 0.f; int e = 0;
        #pragma unroll
        for (int r = 0; r < 8; r++) if (r == lane) { sv = sel_s[r]; e = sel_e[r]; }
        ids[gw * 8 + lane] = e;
        wts[gw * 8 + lane] = sv / (tot + 1e-15f);
    }
}
void moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,
             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T) {
    launch_pdl(moeprep_kernel, dim3(T + (T + 15) / 16), dim3(512), 0, at::cuda::getCurrentCUDAStream(), p.data_ptr<float>(),
        (int)ldp, logits.data_ptr<float>(), (int)ldl, (int)lo_off, bias.data_ptr<float>(), gain.data_ptr<float>(),
        (__nv_bfloat16*)pn.data_ptr(), ids.data_ptr<int>(), wts.data_ptr<float>(), (int)T);
}
'''
# insert before the end of CUDA_SRC
cuda_end = s.index('"""\n\nCPP_SRC = """')
s = s[:cuda_end] + MOEPREP + s[cuda_end:]
s = sub1(s, 'CPP_SRC = """\n', 'CPP_SRC = """\nvoid moeprep(torch::Tensor p, int64_t ldp, torch::Tensor logits, int64_t ldl, int64_t lo_off, torch::Tensor bias,\n             torch::Tensor gain, torch::Tensor pn, torch::Tensor ids, torch::Tensor wts, int64_t T);\n')
s = sub1(s, '"moe5_up", "moe5_down", "moeL"],', '"moe5_up", "moe5_down", "moeL", "moeprep"],')
s = s.replace('"muse_layer_v22"', f'"muse_layer_{TAG}"').replace('"muse_layer_v22_attn"', f'"muse_layer_{TAG}_attn"')

# ---------------- python: moe module, prepare, kernel_fn ----------------
MOEPY = (
    '\n\nMOE_SRC = r"""' + moe + '"""\n'
    + 'MOE_CPP = """' + moe_cpp + '"""\n'
    + f'''_moe = None


def _moe_mod():
    global _moe
    if _moe is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _moe = load_inline("muse_layer_{TAG}_moe", cpp_sources=MOE_CPP, cuda_sources=MOE_SRC, functions=["moe_forward"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"], verbose=False)
    return _moe


SIB_MAX_M = 256
''' + "\n" + helpers)
anchor = "\n\n_MAX_CLUSTERS = {"
s = sub1(s, anchor, MOEPY + anchor)

# prepare: drop the old expert packs, add the sibling's
old_prep = s[s.index('    st["w13p"] = pack_experts('):s.index('    st["gs13"] = (weights["w13_gs"]')]
s = sub1(s, old_prep, '''    _moe_mod()
    I = weights["w13"].shape[1] // 2
    assert I == 4096 and weights["w2"].shape[1] == 4096
    ar8 = torch.arange(8, device=dev)
    mt1 = torch.arange(512, device=dev).view(512, 1)
    rows13 = torch.cat([8 * mt1 + ar8, I + 8 * mt1 + ar8], dim=1)            # [512, 16]: 8 gate + 8 up rows
    rows2 = 16 * torch.arange(256, device=dev).view(256, 1) + torch.arange(16, device=dev)  # [256, 16]
    mw1 = torch.empty((LOCAL_EXPERTS, 512, 32, 1152), dtype=torch.uint8, device=dev)
    mw2 = torch.empty((LOCAL_EXPERTS, 256, 32, 1152), dtype=torch.uint8, device=dev)
    for e in range(LOCAL_EXPERTS):
        mw1[e] = _sib_repack(weights["w13"][e], weights["w13_sf"][e], rows13)
        mw2[e] = _sib_repack(weights["w2"][e], weights["w2_sf"][e], rows2)
    st["mw1"], st["mw2"] = mw1, mw2
    st["mgs1"] = (weights["w13_gs"][:LOCAL_EXPERTS].float() * 128.0).contiguous()
    st["mgs2"] = (weights["w2_gs"][:LOCAL_EXPERTS].float() * 128.0).contiguous()
    # 0xFFFF everywhere: rows not yet written in a call (the moe kernel restores this after each call)
    st["minter"] = torch.full((SIB_MAX_M * 8, 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
    st["mzbuf"] = torch.full((SIB_MAX_M * 8, 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)
    st["mctrl"] = torch.zeros((128,), dtype=torch.int32, device=dev)
    st["mxp"] = torch.zeros(((SIB_MAX_M * 8 + 64 * 160) * 8192,), dtype=torch.uint8, device=dev)
    st["mip"] = torch.zeros(((SIB_MAX_M * 8 + 64 * 160) * 8192,), dtype=torch.uint8, device=dev)
    st["mgrid"] = torch.cuda.get_device_properties(dev).multi_processor_count
''')

# kernel_fn: new MoE section
i0 = s.index("    ids = torch.empty((T, TOP_K), device=dev, dtype=torch.int32)\n    wts = ")
i1 = s.index("    if T <= GEMV_MAX_T:\n        ext.wgemm(st[\"unpooler_t\"]")
s = s[:i0] + '''    ids = torch.empty((T, TOP_K), device=dev, dtype=torch.int32)
    wts = torch.empty((T, TOP_K), device=dev, dtype=torch.float32)
    moe = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    pn = torch.empty((T, D_EXPERT), device=dev, dtype=torch.bfloat16)
    assert T <= SIB_MAX_M
    if T <= GEMV_MAX_T:
        ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T)
    else:
        ldp = D_EXPERT + 2 * N_EXPERTS
        ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T)
    _moe_mod().moe_forward(pn, ids, wts, data["local_start"], st["mw1"], st["mw2"], st["mgs1"], st["mgs2"], st["post_w32"],
                           st["minter"], st["mzbuf"], moe, st["mctrl"], st["mxp"], st["mip"], st["mgrid"], 0)
''' + s[i1:]

open(OUT, "w").write(s)
print("wrote", OUT, len(s))
