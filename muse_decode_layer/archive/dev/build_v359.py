"""v359 = v356 + D1K at T = 1: the moe session's dedicated decode bs-1 MoE kernel (our own team's code, taken from
../muse_moe_w4a16/sub_v221.py; H200 paired lab 1.027x over their A path at bs 1) in place of moe8 + the z-mode tail.
Layer changes to their kernel: PDL (independent loads, griddepcontrol.wait, launch_dependents, then the routing / x
loads), local_start read from the device tensor. Weights: our sibling repack (identical layout). Knobs: _D1K (1 = on),
_D1K_ET (moeprep early trigger, as for moe8).
usage: python3 dev/build_v359.py sub_v356.py sub_v359.py"""
import sys

src, out = sys.argv[1:3]
s = open(src).read()
m = open("../muse_moe_w4a16/sub_v221.py").read()


def grab(name):
    tag = name + ' = r"""'
    i = m.index(tag) + len(tag)
    j = m.index('"""', i)
    return m[i:j]


def rp(t, old, new, cnt=1):
    n = t.count(old)
    assert n == cnt, (old[:100], n)
    return t.replace(old, new)


cu, cpp = grab("_D1K_CUDA"), grab("_D1K_CPP")
cu = rp(cu, "  int local_start;\n", "  const int* ls_ptr;\n")
cu = rp(cu, """  if (warp == W_PROD) {
    id = lane < 8 ? __ldg(p.ids + lane) : -1;
    twv = lane < 8 ? __ldg(p.topw + lane) : 0.f;
    g1v = __ldg(p.gs1 + lane);
    g2v = __ldg(p.gs2 + lane);
    gen = lane == 0 ? ld_relaxed_gpu(p.ctrl) : 0;
  } else if (warp < NCW) {
""", """  int lsv = 0;
  if (warp == W_PROD) {
    g1v = __ldg(p.gs1 + lane);
    g2v = __ldg(p.gs2 + lane);
    gen = lane == 0 ? ld_relaxed_gpu(p.ctrl) : 0;
    lsv = __ldg(p.ls_ptr);
    asm volatile("griddepcontrol.wait;" ::: "memory");   // layer: routing and x come from moeprep
    asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
    id = lane < 8 ? __ldg(p.ids + lane) : -1;
    twv = lane < 8 ? __ldg(p.topw + lane) : 0.f;
  } else if (warp < NCW) {
    asm volatile("griddepcontrol.wait;" ::: "memory");
""")
cu = rp(cu, "    const int le = id - p.local_start;\n", "    const int le = id - lsv;\n")
cu = rp(cu, "torch::Tensor topw, int64_t local_start, torch::Tensor w1,", "torch::Tensor topw, torch::Tensor ls, torch::Tensor w1,")
cu = rp(cu, "  p.local_start = (int)local_start;\n", "  p.ls_ptr = ls.data_ptr<int>();\n")
cu = rp(cu, """  d1k::d1k_kernel<<<(int)grid, d1k::NTHREADS, d1k::SMEM_BYTES, at::cuda::getCurrentCUDAStream()>>>(p);
""", """  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((unsigned)grid);
  cfg.blockDim = dim3(d1k::NTHREADS);
  cfg.dynamicSmemBytes = d1k::SMEM_BYTES;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  at[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = at;
  cfg.numAttrs = 1;
  TORCH_CHECK(cudaLaunchKernelEx(&cfg, d1k::d1k_kernel, p) == cudaSuccess, "d1k launch");
""")
cpp = rp(cpp, "torch::Tensor topw, int64_t local_start, torch::Tensor w1,", "torch::Tensor topw, torch::Tensor ls, torch::Tensor w1,")
assert '"""' not in cu and '"""' not in cpp

block = '''

# v359: D1K, the moe session's dedicated decode bs-1 MoE kernel (../muse_moe_w4a16 sub_v221.py; H200 paired lab 1.027x
# over their A path at bs 1): dynamic unit queue, x B fragments at entry, phase-1 B rows prefetched per K half by an aux
# warp, last-arriver reductions, distributed combine -> y (bf16). Layer: PDL + local_start from the device tensor.
D1K_SRC = r"""''' + cu + '''"""
D1K_CPP = r"""''' + cpp + '''"""
_d1k = None


def _d1k_mod():
    global _d1k
    if _d1k is None:
        os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
        _d1k = load_inline("muse_layer_v359_d1k", cpp_sources=D1K_CPP, cuda_sources=D1K_SRC, functions=["d1k_forward"],
                           extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"], verbose=False)
    return _d1k

'''
s = rp(s, "\n\ndef _m8_fixed_ok():\n", block + "\ndef _m8_fixed_ok():\n")
s = rp(s, '_MOE8_MAXT = 1   # moe8 handles T <= 32 (8-token chunks per expert)\n', '_MOE8_MAXT = 1   # moe8 handles T <= 32 (8-token chunks per expert)\n_D1K = int(os.environ.get("MUSE_D1K", "1"))   # v359: D1K at T = 1 (0: moe8)\n'
       '_D1K_ET = int(os.environ.get("MUSE_D1K_ET", "1"))   # v359: moeprep early trigger before D1K\n')
s = rp(s, " + ((_moe8_mod, (lambda: _moe8_mod(_M8FIXV))) if _MOE8 else ())]",
       " + ((_moe8_mod, (lambda: _moe8_mod(_M8FIXV))) if _MOE8 else ()) + ((_d1k_mod,) if _D1K else ())]")
s = rp(s, '''    st["mgs1"] = (weights["w13_gs"][:LOCAL_EXPERTS].float() * 128.0).contiguous()
''', '''    st["mgs1"] = (weights["w13_gs"][:LOCAL_EXPERTS].float() * 128.0).contiguous()
    if _D1K:   # v359: D1K scratch (sentinel-filled; the kernel restores it) and its call counter
        st["d1k"] = {"inter": torch.full((16, 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16),
                     "zbuf": torch.full((16, 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16),
                     "ssp": torch.full((2 * 8 * 256,), -1, dtype=torch.int32, device=dev).view(torch.float32),
                     "ctrl": torch.zeros((64,), dtype=torch.int32, device=dev),
                     "trace": torch.zeros((1,), dtype=torch.int64, device=dev),
                     "grid": torch.cuda.get_device_properties(dev).multi_processor_count}
''')
# dispatch: T = 1 -> moeprep, D1K (y), the T <= 8 unpooler on y and the plain bnd4
s = rp(s, "    ucz = bool(_UCZ and T == 1 and _MOE8 and T <= _MOE8_MAXT and T > _RIKMAX and not (T == 1 and _MOE8_FUSE2) and _MOEH == 0)\n",
       "    d1 = bool(_D1K and T == 1 and \"d1k\" in st and not _MOE8_FUSE2 and not ert)   # v359\n"
       "    ucz = bool(_UCZ and T == 1 and _MOE8 and T <= _MOE8_MAXT and T > _RIKMAX and not (T == 1 and _MOE8_FUSE2) and _MOEH == 0) and not d1\n")
s = rp(s, "                      1 | ((_MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0), rfl, 132)\n"
          "          if _MOE8 and T <= _MOE8_MAXT:\n",
       "                      1 | ((_D1K_ET if d1 else _MPETRIG if (_MOE8 and T <= _MOE8_MAXT) else _MPETRIGS) << 1) | (8 if ert else 0), rfl, 132)\n"
       "          if d1:\n"
       "            dk = st[\"d1k\"]\n"
       "            _d1k_mod().d1k_forward(pn, ids, wts, data[\"local_start\"], st[\"mw1\"], st[\"mw2\"], st[\"mgs1\"], st[\"mgs2\"],\n"
       "                                   st[\"post_w32\"], dk[\"inter\"], dk[\"zbuf\"], moe, dk[\"ctrl\"], dk[\"trace\"], dk[\"grid\"], dk[\"ssp\"])\n"
       "          elif _MOE8 and T <= _MOE8_MAXT:\n")
open(out, "w").write(s)
print("wrote", out, len(s))
