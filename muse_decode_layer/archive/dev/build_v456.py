"""v456 MPC: moeprep launched with a max-shared-memory carveout preference (per-launch attribute, captured in the graph),
so its CTAs can sit beside the T 9..32 pooler (wgemmc, ~163 KB dynamic smem) and finish their prologue before the pooler
ends (TL: at T = 8 moeprep starts right after bnd4 #1; at T 16 / 32 only as the pooler's CTAs exit, +2 us). clear bit 16;
knob _MPC (bit 0: T <= 32 call sites, bit 1: the T > 32 call site).  usage: python dev/build_v456.py in.py out.py"""
import sys
src, out = sys.argv[1:3]
s = open(src).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (n, old[:100])
    s = s.replace(old, new)


rep("""DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }""",
    """template <typename... KArgs, typename... Args>
static void launch_pdl_cv(void (*kern)(KArgs...), dim3 grid, dim3 block, size_t smem, cudaStream_t st, int carve, Args&&... args) {   // v456
cudaLaunchConfig_t cfg = {};
cfg.gridDim = grid; cfg.blockDim = block; cfg.dynamicSmemBytes = smem; cfg.stream = st;
cudaLaunchAttribute attr[2];
attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
attr[0].val.programmaticStreamSerializationAllowed = 1;
attr[1].id = cudaLaunchAttributePreferredSharedMemoryCarveout;
attr[1].val.sharedMemCarveout = (unsigned)carve;
cfg.attrs = attr; cfg.numAttrs = 2;
cudaError_t e = cudaLaunchKernelEx(&cfg, kern, std::forward<Args>(args)...);
TORCH_CHECK(e == cudaSuccess, "launch: ", cudaGetErrorString(e));
}
DEV uint32_t smem_u32(const void* p) { return (uint32_t)__cvta_generic_to_shared(p); }""")
rep("""int* rf = (clear & 8) ? rfl.data_ptr<int>() : nullptr;
launch_pdl(moeprep_kernel, dim3(T + (route ? (T + 15) / 16 : 0)), dim3(512), 0, at::cuda::getCurrentCUDAStream(), p.data_ptr<float>(),""",
    """int* rf = (clear & 8) ? rfl.data_ptr<int>() : nullptr;
if (clear & 16) launch_pdl_cv(moeprep_kernel, dim3(T + (route ? (T + 15) / 16 : 0)), dim3(512), 0, at::cuda::getCurrentCUDAStream(), 100, p.data_ptr<float>(),
(int)ldp, logits.data_ptr<float>(), (int)ldl, (int)lo_off, bias.data_ptr<float>(), gain.data_ptr<float>(),
(__nv_bfloat16*)pn.data_ptr(), ids.data_ptr<int>(), wts.data_ptr<float>(), (int)T,
hdead.numel() ? (const __nv_bfloat16*)hdead.data_ptr() : (const __nv_bfloat16*)nullptr, (int)(clear & 15),
(const int*)rf, rf ? rf + 1 : nullptr, (int)rtarget);
else
launch_pdl(moeprep_kernel, dim3(T + (route ? (T + 15) / 16 : 0)), dim3(512), 0, at::cuda::getCurrentCUDAStream(), p.data_ptr<float>(),""")
rep("""                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0), rfl, 132)""",
    """                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0) | (16 if (_MPC & 1) else 0), rfl, 132)""")
rep("""ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 0, h, 1, st["nozi"], 0)""",
    """ext.moeprep(p, D_EXPERT, logits, N_EXPERTS, 0, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 0, h, 1 | (16 if (_MPC & 1) else 0), st["nozi"], 0)""")
rep("""ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, 0 if _MPDRY32 else 4, st["nozi"], 0)""",
    """ext.moeprep(pr, ldp, pr[:, D_EXPERT:], ldp, N_EXPERTS, st["router_bias"], st["g_preexp"], pn, ids, wts, T, 1, h, (0 if _MPDRY32 else 4) | (16 if (_MPC & 2) else 0), st["nozi"], 0)""")
rep('_ERT = int(os.environ.get("MUSE_ERT", "0"))', '_ERT = int(os.environ.get("MUSE_ERT", "0"))\n_MPC = int(os.environ.get("MUSE_MPC", "0"))   # v456: moeprep max-smem carveout (1: T <= 32, 2: T > 32)')
open(out, "w").write(s)
compile(s, out, "exec")
print(out, len(s.encode()))
