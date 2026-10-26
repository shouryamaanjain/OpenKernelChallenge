"""v148 = v147 with the layer's MoE rebased onto muse_moe_w4a16 v107 (inter / zbuf copies by call parity, sentinel
restore mid-call from the recorded routing, staged W13 epilogue, no dynamic pool when W units cover the grid).
Earlier: v132 = v131 with the layer's MoE rebased onto muse_moe_w4a16 v94 (their kernel verbatim + a layer adapter), so that
their later start-up fixes merge cleanly. Adapter: local_start read on the device (layer input tensor), PDL (wait
before the routing ids, trigger right after), padding rows at ZSCR = 256 x 8 (the layer's inter / zbuf buffers),
the layer's moe_forward signature (logits / rbias / rik / ss ignored) and a PDL launch; knobs packed into `rr`
(bit 0 rr, bits 8-15 DQ_PER_CTA (theirs 4, the layer's fork 0), bit 16 the layer's adaptive W cost: x1.5 when a
phase's W units do not cover the grid)."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v147.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v148.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v148"
SIB = sys.argv[4] if len(sys.argv) > 4 else "/home/ubuntu/okc-work/muse_moe_w4a16/sub_v107.py"
src = open(SRC).read()
OLDTAG = re.search(r'"muse_layer_(v\d+)_moe"', src).group(1)


def rep(s, old, new, cnt=1):
    assert s.count(old) == cnt, (s.count(old), old[:140])
    return s.replace(old, new)


def extract(s, v):
    m = re.search(r'^' + v + r'\s*=\s*r?"""', s, re.M)
    i = m.end(); j = s.index('"""', i)
    return i, j


sib = open(SIB).read()
i, j = extract(sib, "CUDA_SRC")
k = sib[i:j]
# ---- adapter
k = rep(k, """#ifndef DQ_PER_CTA
#define DQ_PER_CTA 4                         // dynamic pool: A units per CTA (at most a quarter of the phase's)
#endif""", """#define DQ_PER_CTA p.dqpc                     // dynamic pool: A units per CTA (at most a quarter of the phase's); theirs 4
constexpr int ZSCR = 256 * TOPK;             // layer: scratch inter / zbuf row for padding columns (M <= 256)""")
n_pad = k.count("(int)S.pairs[base + min(ca, d.ncols - 1)] : MAXPAIRS") + k.count("(int)S.pairs[base + min(cb, d.ncols - 1)] : MAXPAIRS") \
    + k.count("(int)S.pairs[base + min(col, d.ncols - 1)] : MAXPAIRS)")
assert n_pad == 3, n_pad
k = k.replace("(int)S.pairs[base + min(ca, d.ncols - 1)] : MAXPAIRS", "(int)S.pairs[base + min(ca, d.ncols - 1)] : ZSCR")
k = k.replace("(int)S.pairs[base + min(cb, d.ncols - 1)] : MAXPAIRS", "(int)S.pairs[base + min(cb, d.ncols - 1)] : ZSCR")
k = k.replace("(int)S.pairs[base + min(col, d.ncols - 1)] : MAXPAIRS)", "(int)S.pairs[base + min(col, d.ncols - 1)] : ZSCR)")
assert "MAXPAIRS)" not in k.replace("[MAXPAIRS]", ""), "another padding use of MAXPAIRS"
k = rep(k, "constexpr size_t CROWS = (size_t)(MAXPAIRS + 1) * HD;", "constexpr size_t CROWS = (size_t)(ZSCR + 1) * HD;   // layer: per copy [ZSCR + 1][HD]")
k = rep(k, "  int dqgrab;                // dynamic pool: A units claimed per atomic\n",
        "  int dqgrab;                // dynamic pool: A units claimed per atomic\n"
        "  int dqpc;                  // layer: DQ_PER_CTA at run time\n"
        "  int wadapt;                // layer: W unit cost x1.5 when a phase's W units do not cover the grid\n"
        "  const int* ls_ptr;         // layer: local_start (device tensor input)\n")
k = rep(k, """    cw = wcost(nv);
    S.nche[S.order[lane]] = P;
  }""", """    cw = wcost(nv);
    S.nche[S.order[lane]] = P;
  }
  if (p.wadapt) {
    // layer (H200, d32): W units confined to part of the grid finish last at the base cost (those CTAs also run A
    // units); x1.5 balanced them. With W units on every CTA the base costs are right.
    int nwu = P * (NMT1 / WMT);
#pragma unroll
    for (int d = 16; d > 0; d >>= 1) nwu += __shfl_xor_sync(FULL, nwu, d);
    if (isw && nwu < (int)gridDim.x) cw = cw * 3 / 2;
  }""")
k = rep(k, """  const unsigned gen = tid == 0 ? (unsigned)ld_relaxed(p.ctrl + C_GEN) : 0u;
  int idv[4];""", """  const unsigned gen = tid == 0 ? (unsigned)ld_relaxed(p.ctrl + C_GEN) : 0u;
  const int lstart = __ldg(p.ls_ptr);   // layer input: available before the dependency wait
  // layer: the routing ids, weights and token rows come from the previous kernel (moeprep)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  int idv[4];""")
k = rep(k, "    const int le = idv[u] - p.local_start;", "    const int le = idv[u] - lstart;")
k = rep(k, "    const int le = __ldg(p.ids + i) - p.local_start;", "    const int le = __ldg(p.ids + i) - lstart;")
assert "p.local_start" not in k.split("void moe_forward")[0], "another local_start use"
# moe_forward: the layer's signature, PDL launch
k = rep(k, """void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, int64_t local_start, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, torch::Tensor prevr,
                 int64_t grid, int64_t rr) {
  Params p;""", """void moe_forward(torch::Tensor x, torch::Tensor ids, torch::Tensor topw, torch::Tensor ls, torch::Tensor w1,
                 torch::Tensor w2, torch::Tensor gs1, torch::Tensor gs2, torch::Tensor postw, torch::Tensor inter,
                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, torch::Tensor prevr,
                 int64_t grid, int64_t rr, torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss) {
  Params p;
  p.ls_ptr = ls.data_ptr<int>();
  p.dqpc = (int)((rr >> 8) & 255);
  p.wadapt = (int)((rr >> 16) & 1);
  rr &= 1;
  TORCH_CHECK(rik == 0, "rik is not supported by the rebased moe kernel");""")
k = rep(k, "  p.local_start = (int)local_start;\n", "  p.local_start = 0;   // layer: read from ls_ptr on the device\n")
# launch: find their launch and make it a PDL launch
mlaunch = re.search(r"  moe_kernel<<<[^;]*;\n", k)
if mlaunch:
    k = k[:mlaunch.start()] + """  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3((int)grid); cfg.blockDim = dim3(NTHREADS); cfg.dynamicSmemBytes = SMEM_BYTES;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute attr[1];
  attr[0].id = cudaLaunchAttributeProgrammaticStreamSerialization;
  attr[0].val.programmaticStreamSerializationAllowed = 1;
  cfg.attrs = attr; cfg.numAttrs = 1;
  cudaError_t e = cudaLaunchKernelEx(&cfg, moe_kernel, p, tm1, tm2);
  TORCH_CHECK(e == cudaSuccess, "moe launch: ", cudaGetErrorString(e));
""" + k[mlaunch.end():]
else:
    raise SystemExit("their launch not found: " + k[k.index("void moe_forward"):][-1200:])
# ---- splice into the layer
li, lj = extract(src, "MOE_SRC")
src = src[:li] + k + src[lj:]
# buffers: inter / zbuf in two copies (call parity), the routing record, prevr passed after ip
src = rep(src, '    st["minter"] = torch.full((SIB_MAX_M * 8 + 1, 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)\n'
               '    st["mzbuf"] = torch.full((SIB_MAX_M * 8 + 1, 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)\n',
          '    st["minter"] = torch.full((2 * (SIB_MAX_M * 8 + 1), 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)   # two copies (call parity)\n'
          '    st["mzbuf"] = torch.full((2 * (SIB_MAX_M * 8 + 1), 4096), -1, dtype=torch.int16, device=dev).view(torch.bfloat16)\n'
          '    st["mprevr"] = torch.full((2 * 8192,), 32, dtype=torch.uint8, device=dev)   # moe v107: last call\'s routing per copy\n')
src = rep(src, 'st["mctrl"], st["mxp"], st["mip"], st["mgrid"], _MOERR,', 'st["mctrl"], st["mxp"], st["mip"], st["mprevr"], st["mgrid"], _MOERR,', 3)
src = rep(src, "                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, int64_t grid, int64_t rr,\n"
               "                 torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss);\n",
          "                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, torch::Tensor prevr,\n"
          "                 int64_t grid, int64_t rr, torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss);\n")
# v146 / v147 knobs off by default (o-proj grid: wash; pooler warming: negative on H100)
src = rep(src, "_OGRID = 116   #", "_OGRID = 0   #")
src = rep(src, "_OWARM = 20      #", "_OWARM = 0      #")
assert 'SIB_MAX_M = 256' in src or re.search(r'SIB_MAX_M = 256\b', src), "ZSCR = 256 * TOPK assumes SIB_MAX_M = 256"
src = re.sub(r'"muse_layer_%s(_attn|_moe|_pj)?"' % OLDTAG, lambda m: f'"muse_layer_{TAG}{m.group(1) or ""}"', src)
open(OUT, "w").write(src)
print("wrote", OUT)
