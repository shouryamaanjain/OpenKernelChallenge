"""v173 = v170b with the layer's MoE rebased onto muse_moe_w4a16 v116c (their candidate: WMMA16 W units for 16-token
experts, EARLY2, DEPTHF=2, LTOUCH / HTOUCH, PIPECLAIM, DQ_GRAB=1, DQ_PER_CTA=6, MOE_CW), through v148's adapter (below)
plus the layer's later kernel patches (unpooler warming hooks and the hybrid amax / addend hooks, both inert by
default, kept for the call signature; a depth3 field for the rr bit, unused: DEPTHF replaces it).
v148 notes: v148 = v147 with the layer's MoE rebased onto muse_moe_w4a16 v107 (inter / zbuf copies by call parity, sentinel
restore mid-call from the recorded routing, staged W13 epilogue, no dynamic pool when W units cover the grid).
Earlier: v132 = v131 with the layer's MoE rebased onto muse_moe_w4a16 v94 (their kernel verbatim + a layer adapter), so that
their later start-up fixes merge cleanly. Adapter: local_start read on the device (layer input tensor), PDL (wait
before the routing ids, trigger right after), padding rows at ZSCR = 256 x 8 (the layer's inter / zbuf buffers),
the layer's moe_forward signature (logits / rbias / rik / ss ignored) and a PDL launch; knobs packed into `rr`
(bit 0 rr, bits 8-15 DQ_PER_CTA (theirs 4, the layer's fork 0), bit 16 the layer's adaptive W cost: x1.5 when a
phase's W units do not cover the grid)."""
import re, sys

D = "/home/ubuntu/okc-work/muse_decode_layer/"
SRC = sys.argv[1] if len(sys.argv) > 1 else D + "sub_v170b.py"
OUT = sys.argv[2] if len(sys.argv) > 2 else D + "sub_v173.py"
TAG = sys.argv[3] if len(sys.argv) > 3 else "v173"
SIB = sys.argv[4] if len(sys.argv) > 4 else "/home/ubuntu/okc-work/muse_moe_w4a16/sub_v116c.py"
FLAGS = sys.argv[5].split() if len(sys.argv) > 5 else ["-DMOE_CW", "-DEARLY2", "-DDEPTHF=2", "-DLTOUCH", "-DHTOUCH", "-DPIPECLAIM",
                                                     "-DDQ_GRAB=1", "-DWMMA16"]   # theirs minus DQ_PER_CTA (run time here)
src = open(SRC).read()
OLDTAG = re.search(r'"muse_layer_(v\d+\w*?)_moe"', src).group(1)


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
assert n_pad >= 3, n_pad   # v116c: WMMA16 / A16 epilogues add padding uses (all replaced)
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
""", """  const unsigned gen = tid == 0 ? (unsigned)ld_relaxed(p.ctrl + C_GEN) : 0u;
  const int lstart = __ldg(p.ls_ptr);   // layer input: available before the dependency wait
  // layer: the routing ids, weights and token rows come from the previous kernel (moeprep)
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
""")   # (moe v128+: an IDS8 option sizes the id array next; anchor on the line before it)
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

# ---- the layer's later kernel patches (as in its current MOE_SRC)
k = rep(k, "  uint8_t* prevr;            // per copy: the local expert of every (token, slot) of the last call that used it\n};",
        "  uint8_t* prevr;            // per copy: the local expert of every (token, slot) of the last call that used it\n"
        "  int depth3;                // layer: rr bit 17 (unused here: DEPTHF replaces it)\n"
        "  const uint8_t* wm_base;    // layer: the unpooler's weight tiles (warmed into L2 by the producer warp at the end)\n"
        "  int wm_U, wm_G, wm_n, wm_stride, wm_bytes;   // its units, grid, units warmed per CTA, tile stride / bytes\n"
        "  int amax;                  // layer hybrid (T > 32): the local experts with 1..amax tokens are moe8's (skipped here)\n"
        "  const __nv_bfloat16* addend;   // ... and their share of the output [M][HD], added in the combine (nullptr: none)\n};")
k = rep(k, "    float o[16];\n#pragma unroll\n    for (int q = 0; q < 16; q++) o[q] = 0.f;\n",
        """    float o[16];
    if (p.addend) {   // layer hybrid: moe8's experts' share of this token's output
      const uint4* ap = reinterpret_cast<const uint4*>(p.addend + (size_t)t * HD + f);
      const uint4 a2[2] = {__ldcg(ap), __ldcg(ap + 1)};
      const __nv_bfloat162* ah = reinterpret_cast<const __nv_bfloat162*>(a2);
#pragma unroll
      for (int q = 0; q < 8; q++) { const float2 v = __bfloat1622float2(ah[q]); o[2 * q] = v.x; o[2 * q + 1] = v.y; }
    } else {
#pragma unroll
      for (int q = 0; q < 16; q++) o[q] = 0.f;
    }
""")
k = rep(k, "    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));\n  }\n  __syncthreads();\n",
        """    if (e < NEXP && lane == __ffs(m) - 1) atomicAdd(&S.cnt[e], __popc(m));
  }
  __syncthreads();
  if (p.amax > 0) {   // layer hybrid: moe8 took the experts with at most amax tokens; their pairs are not local here
    for (int i = tid; i < npairs; i += NTHREADS) {
      const int e = S.eid[i];
      if (e < NEXP && S.cnt[e] <= p.amax) S.eid[i] = (unsigned char)NEXP;
    }
    __syncthreads();
    if (tid < NEXP && S.cnt[tid] <= p.amax) S.cnt[tid] = 0;
    __syncthreads();
  }
""")
_a = "      __syncwarp();\n    } else if (warp == W_HELP) {"
_i = k.rindex(_a)
k = k[:_i] + rep(k[_i:], _a,
        """      __syncwarp();
      if (p.wm_n > 0) {   // layer: the unpooler's first tiles into L2 (its CTAs launch only as these exit)
        const int nsec = p.wm_bytes / 32;
        for (int pc = blockIdx.x; pc < p.wm_G; pc += gridDim.x) {
          const int u0 = (int)((long)p.wm_U * pc / p.wm_G), u1 = (int)((long)p.wm_U * (pc + 1) / p.wm_G);
          const int nt = min(p.wm_n & 255, u1 - u0);
          if (p.wm_n & 256) {   // bulk L2 prefetch: fire and forget (does not hold the CTA; partial warming)
            if (lane < nt)
              asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(p.wm_base + (size_t)(u0 + lane) * p.wm_stride),
                           "r"(p.wm_bytes & ~15) : "memory");
          } else {              // real loads, all in flight at once (one round trip; holds the warp until they land)
            unsigned acc = 0;
            const int tot = nt * nsec;   // sectors over the CTA's first nt tiles
            for (int s0 = lane; s0 < tot; s0 += 32 * 32) {
              unsigned v[32];
#pragma unroll
              for (int j = 0; j < 32; j++) {
                const int s1 = s0 + 32 * j;
                v[j] = 0;
                if (s1 < tot) {
                  const unsigned* w = reinterpret_cast<const unsigned*>(p.wm_base + (size_t)(u0 + s1 / nsec) * p.wm_stride);
                  asm volatile("ld.global.cg.b32 %0, [%1];" : "=r"(v[j]) : "l"(w + 8 * (s1 % nsec)));
                }
              }
#pragma unroll
              for (int j = 0; j < 32; j++) acc ^= v[j];
            }
            if (acc == 0x9E3779B9u && p.wm_U < 0) p.ctrl[0] = 0;   // never: keeps the loads
          }
        }
      }
    } else if (warp == W_HELP) {""")
k = rep(k, "                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, torch::Tensor prevr,\n"
           "                 int64_t grid, int64_t rr, torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss) {\n  Params p;",
        "                 torch::Tensor zbuf, torch::Tensor out, torch::Tensor ctrl, torch::Tensor xp, torch::Tensor ip, torch::Tensor prevr,\n"
        "                 int64_t grid, int64_t rr, torch::Tensor logits, torch::Tensor rbias, int64_t rik, torch::Tensor ss,\n"
        "                 torch::Tensor wm, int64_t wm_U, int64_t wm_G, int64_t wm_n, int64_t wm_stride, int64_t wm_bytes,\n"
        "                 int64_t amax, torch::Tensor addend) {\n  Params p;\n"
        "  p.amax = (int)amax;\n"
        "  p.addend = addend.numel() ? reinterpret_cast<const __nv_bfloat16*>(addend.data_ptr()) : nullptr;")
k = rep(k, "  p.wadapt = (int)((rr >> 16) & 1);\n", "  p.wadapt = (int)((rr >> 16) & 1);\n  p.depth3 = (int)((rr >> 17) & 1);\n")
k = rep(k, "  p.prevr = prevr.data_ptr<uint8_t>();\n",
        "  p.prevr = prevr.data_ptr<uint8_t>();\n"
        "  p.wm_base = wm_n > 0 ? (const uint8_t*)wm.data_ptr() : nullptr;\n"
        "  p.wm_U = (int)wm_U; p.wm_G = (int)wm_G; p.wm_n = wm_n > 0 ? (int)wm_n : 0; p.wm_stride = (int)wm_stride; p.wm_bytes = (int)wm_bytes;\n")
# ---- splice into the layer (its MOE_CPP / call sites already match this signature)
li, lj = extract(src, "MOE_SRC")
src = src[:li] + k + src[lj:]
old_flags = 'extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"], verbose=False)'
i = src.index("def _moe_mod():")
j = src.index(old_flags, i)
src = src[:j] + 'extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math"] + ' + repr(FLAGS) + ', verbose=False)' + src[j + len(old_flags):]
# their run-time pool size (DQ_PER_CTA 6) through the layer's rr bits 8-15
src = rep(src, '_MOERR = int(os.environ.get("MUSE_MOERR", str((0 << 8) | (1 << 16))))', '_MOERR = int(os.environ.get("MUSE_MOERR", str((6 << 8) | (1 << 16))))')
src = re.sub(r'"muse_layer_v\d+\w*?(_attn|_moe|_uk|_m8)"', lambda m: f'"muse_layer_{TAG}{m.group(1)}"', src)
src = re.sub(r'"muse_layer_v\d+[a-z]*"', f'"muse_layer_{TAG}"', src)
open(OUT, "w").write(src)
print("wrote", OUT, len(src))
