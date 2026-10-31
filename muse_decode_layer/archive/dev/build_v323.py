"""v323 = v318 + LFSS for the embedded XMOE (T >= 17): phase B epilogue tiles add each route row's sum of squares into
ss (scratch[1] head, EMAX floats: shuffle over the 8 lanes of a token, one red.add per token per tile), and the final pass
becomes lfin2: 256 threads per token, 16 columns each, rs from ss (no row reductions, no block syncs; lfin needed 90
registers -> 1 CTA per SM, two waves at T 256, 8 us on the critical path). lfin2 zeroes its routes' ss entries after use.
Build define -DOKC_LFSS=1 follows _X_LFSS at call time (env MUSE_LFSS, default 1).
usage: python dev/build_v323.py   (reads sub_v318.py, writes sub_v323.py)"""
SRC, OUT = "sub_v318.py", "sub_v323.py"
s = open(SRC).read()


def rep(old, new, cnt=1):
    global s
    n = s.count(old)
    assert n == cnt, (old[:150], n)
    s = s.replace(old, new)


rep("constexpr int WGS_SLOTS = 160;\n", "#ifndef OKC_LFSS\n#define OKC_LFSS 0\n#endif\nconstexpr int WGS_SLOTS = 160;\n")
rep("""#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tk = tok0 + h;
if (tk < cnt) {
st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
}
}""", """#pragma unroll
for (int h = 0; h < 2; ++h) {
const int tk = tok0 + h;
if (tk < cnt) {
st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0), d4[h] * w0);
st_keep_f32(p.ybuf + ((size_t)(jst + tk) * HD + n0 + 8), d4[2 + h] * w1);
}
}
#if OKC_LFSS
{
float q0 = 0.f, q1 = 0.f;
if (tok0 < cnt) { const float a0 = d4[0] * w0, a1 = d4[2] * w1; q0 = a0 * a0 + a1 * a1; }
if (tok0 + 1 < cnt) { const float a0 = d4[1] * w0, a1 = d4[3] * w1; q1 = a0 * a0 + a1 * a1; }
#pragma unroll
for (int o = 4; o < 32; o <<= 1) { q0 += __shfl_xor_sync(0xffffffffu, q0, o); q1 += __shfl_xor_sync(0xffffffffu, q1, o); }
if (g == 0) {
if (tok0 < cnt) atomicAdd(p.ss + jst + tok0, q0);
if (tok0 + 1 < cnt) atomicAdd(p.ss + jst + tok0 + 1, q1);
}
}
#endif""")
# lfin2 kernel (after lfin) + its launch
rep("""}  // namespace okc
void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M) {""", """#if OKC_LFSS
__global__ void __launch_bounds__(256) lfin2_kernel(const float* __restrict__ ybuf, float* __restrict__ ss, const int* __restrict__ posg,
    const float* __restrict__ tw, __nv_bfloat16* __restrict__ out, int* __restrict__ ctr, int* __restrict__ doneA,
    int* __restrict__ xready, int* __restrict__ doneAs, int jmax) {
  const int tk = blockIdx.x, tid = threadIdx.x;
  float w[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) w[s] = __ldg(tw + tk * 8 + s);
  asm volatile("griddepcontrol.wait;\\n" ::: "memory");
  if (tk == 0) {
    for (int i = tid; i < jmax; i += 256) { doneA[i] = 0; xready[i] = 0; }
    for (int i = tid; i < jmax * 16; i += 256) doneAs[i] = 0;
    if (tid < 2) ctr[tid] = 0;
  }
  int q[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) q[s] = __ldcg(posg + tk * 8 + s);
  float rs[8];
  #pragma unroll
  for (int s = 0; s < 8; ++s) rs[s] = q[s] >= 0 ? w[s] * rsqrtf(__ldcg(ss + q[s]) * (1.f / HD) + 1e-8f) : 0.f;
  float acc[16];
  #pragma unroll
  for (int i = 0; i < 16; ++i) acc[i] = 0.f;
  #pragma unroll 2
  for (int s = 0; s < 8; ++s) {
    if (q[s] < 0) continue;
    const float4* src = reinterpret_cast<const float4*>(ybuf + (size_t)q[s] * HD) + tid * 4;
    const float4 v0 = __ldcg(src), v1 = __ldcg(src + 1), v2 = __ldcg(src + 2), v3 = __ldcg(src + 3);
    const float r = rs[s];
    acc[0] += r * v0.x; acc[1] += r * v0.y; acc[2] += r * v0.z; acc[3] += r * v0.w;
    acc[4] += r * v1.x; acc[5] += r * v1.y; acc[6] += r * v1.z; acc[7] += r * v1.w;
    acc[8] += r * v2.x; acc[9] += r * v2.y; acc[10] += r * v2.z; acc[11] += r * v2.w;
    acc[12] += r * v3.x; acc[13] += r * v3.y; acc[14] += r * v3.z; acc[15] += r * v3.w;
  }
  uint4 o[2];
  uint32_t* ow = reinterpret_cast<uint32_t*>(o);
  #pragma unroll
  for (int i = 0; i < 8; ++i) {
    __nv_bfloat162 v = __floats2bfloat162_rn(acc[2 * i], acc[2 * i + 1]);
    ow[i] = *reinterpret_cast<uint32_t*>(&v);
  }
  uint4* dst = reinterpret_cast<uint4*>(out + (size_t)tk * HD + tid * 16);
  dst[0] = o[0]; dst[1] = o[1];
  __syncthreads();   // every thread has read ss: clear this token's routes for the next call
  if (tid < 8 && q[tid] >= 0) ss[q[tid]] = 0.f;
}
#endif
}  // namespace okc
void okc_fin(std::vector<torch::Tensor> scratch, torch::Tensor tw, torch::Tensor out, int64_t M) {""")
rep("""  cudaLaunchKernelEx(&cfg, okc::lfin_kernel, (const float*)ybuf, (const int*)scratch[4].data_ptr(), (const float*)tw.data_ptr(),
                     (__nv_bfloat16*)out.data_ptr(), ib, ib + 8, ib + 8 + 512, doneAs, (int)okc::JMAX);
}""", """#if OKC_LFSS
  cfg.blockDim = dim3(256);
  cudaLaunchKernelEx(&cfg, okc::lfin2_kernel, (const float*)ybuf, ss, (const int*)scratch[4].data_ptr(), (const float*)tw.data_ptr(),
                     (__nv_bfloat16*)out.data_ptr(), ib, ib + 8, ib + 8 + 512, doneAs, (int)okc::JMAX);
#else
  cudaLaunchKernelEx(&cfg, okc::lfin_kernel, (const float*)ybuf, (const int*)scratch[4].data_ptr(), (const float*)tw.data_ptr(),
                     (__nv_bfloat16*)out.data_ptr(), ib, ib + 8, ib + 8 + 512, doneAs, (int)okc::JMAX);
#endif
}""")
# python: build follows the knob (only meaningful with XLFIN, the layer default)
rep('''    xe = _X__ext(tuple(_X__main_defines(xs["sfx"])) + xs["sfx"])''',
    '''    xsf = tuple(d for d in xs["sfx"] if d != "-DOKC_LFSS=1") + (("-DOKC_LFSS=1",) if _X_LFSS and _XLFIN and xs["sfx"] else ())   # v323
    xe = _X__ext(tuple(_X__main_defines(xsf)) + xsf)''')
rep('''    prmt = _X_PRMT_SCALES and _X__scales_prmt_exact(weights["w13_sf"][:LOCAL_EXPERTS], weights["w2_sf"][:LOCAL_EXPERTS])
    return ("-DOKC_PRMTSC=1",) if prmt else ()''', '''    prmt = _X_PRMT_SCALES and _X__scales_prmt_exact(weights["w13_sf"][:LOCAL_EXPERTS], weights["w2_sf"][:LOCAL_EXPERTS])
    sfx = ("-DOKC_PRMTSC=1",) if prmt else ()
    if prmt and _X_LFSS and _XLFIN:   # v323: the LFSS build
        sfx = sfx + ("-DOKC_LFSS=1",)
    return sfx''')
rep('''    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    mods = [tuple(_X__main_defines(state["sfx"])) + state["sfx"]]''', '''    state["sfx"] = ("-DOKC_PRMTSC=1",) if prmt else ()
    if prmt and _X_LFSS and _XLFIN:   # v323: compile (or reuse) the LFSS build
        state["sfx"] = state["sfx"] + ("-DOKC_LFSS=1",)
    mods = [tuple(_X__main_defines(state["sfx"])) + state["sfx"]]''')
rep("_X_PDL = bool(int(os.environ.get(\"MUSE_XPDL\", \"1\")))",
    "_X_PDL = bool(int(os.environ.get(\"MUSE_XPDL\", \"1\")))\n_X_LFSS = bool(int(os.environ.get(\"MUSE_LFSS\", \"1\")))   # v323: route sums of squares in phase B + lfin2")
open(OUT, "w").write(s)
compile(s, OUT, "exec")
print("wrote", OUT, len(s.encode()))
