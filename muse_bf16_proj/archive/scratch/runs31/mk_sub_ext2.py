# Build scratch/runs31/sub_v115ext2.py from sub_v115ext.py (EXT v1): v2 = one escape per escape-CTA thread (all m x
# loads, then the reds), 8 S escape CTAs, pipelined non-waiting fetch (relaxed flag load -> cp.async of the corrections
# into smem -> zero + consumed count, one stage per unit from mid-loop on), CP == 0 only.
import ast
src = open('scratch/runs31/sub_v115ext.py').read()
def rep(old, new, cnt=1):
    global src
    assert src.count(old) == cnt, (src.count(old), old[:100])
    src = src.replace(old, new)
rep('load_inline("muse_proj_v115ext"', 'load_inline("muse_proj_v115ext2"')
a = src.index('// EXT escape CTAs: for every escape')
b = src.index('template <int MT, int ST, int WK, int S, int RT, int D9, int XJ, int OB = 1, int CP = 0, int KUC = 0, int OPT = 0, int WR = 1>\n__global__')
src = src[:a] + r'''// EXT escape CTAs: thread i takes escape i (row, col, true w, decoded v): its m x values are loaded at once, then the
// two exact products w x and -v x per token go into the FP32 buffer [N][mpad] (red.add); each escape CTA then counts
// itself done on the flag (ctl[0]).
template <int MAXT>
DEV void ext_escapes(uint32_t* ctl, const __nv_bfloat16* __restrict__ x, int m, int K, int E) {
  const int ne = (int)__ldcg(ctl + 2), mpad = (int)__ldcg(ctl + 4);
  const uint2* rec = (const uint2*)(ctl + 8);
  float* buf = (float*)(ctl + ((8 + 2 * ne + 3) & ~3));
  for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < ne; i += E * blockDim.x) {
    const uint2 ab = __ldg(rec + i);
    const int row = (int)(ab.x & 8191u), col = (int)(ab.x >> 13);
    const float wv = __uint_as_float((ab.y & 0xFFFFu) << 16), vv = __uint_as_float(ab.y & 0xFFFF0000u);
    float xf[MAXT];
#pragma unroll
    for (int t = 0; t < MAXT; t++) xf[t] = t < m ? __bfloat162float(x[(size_t)t * K + col]) : 0.f;
    float* dst = buf + (size_t)row * mpad;
#pragma unroll
    for (int t = 0; t < MAXT; t++)
      if (t < m) { atomicAdd(dst + t, wv * xf[t]); atomicAdd(dst + t, -vv * xf[t]); }
  }
  __syncthreads();
  if (threadIdx.x == 0) { __threadfence(); atomicAdd(ctl, 1u); }
}
''' + src[b:]
rep('  constexpr int EXT_E = EXT_ ? 4 * S : 0;', '  constexpr int EXT_E = EXT_ ? 8 * S : 0;')
rep('    if ((int)blockIdx.x < EXT_E) { ext_escapes(ctl_, x, m, K, EXT_E); return; }', '    if ((int)blockIdx.x < EXT_E) { ext_escapes<8 * MT>(ctl_, x, m, K, EXT_E); return; }')
rep('!(OPT & 8388608) && !(OPT & (2048 | 16384))), "EXT: escape-free plain rd (no owner split, MINI, MW, SWE, F11)");',
    '!(OPT & 8388608) && !(OPT & (2048 | 16384)) && CP == 0), "EXT: escape-free plain rd (no owner split, MINI, MW, SWE, F11, CP)");')
a = src.index('  // EXT: warp 0 of an output-owning CTA fetches its corrections into smem once the escape CTAs are done')
b = src.index('  auto step = [&](const int s, const int n) {\n    uint32_t b[MT][8];')
src = src[:a] + r'''  // EXT: warp 0 of an output-owning CTA moves one stage per call from mid-loop on, so no load is waited for in the step
  // that issues it: 0 relaxed flag load; 1 flag >= EXT_E -> cp.async of the CTA's corrections into smem (else reload
  // the flag); 2 wait, zero the global slice, count the CTA consumed (the atomic's result is read at the end); 3 done
  __shared__ __align__(16) float4 ext_c[EXT_ ? NI : 1];
  int ext_st = 0;
  uint32_t ext_f = 0u, ext_old = 0u;
  auto ext_slice = [&](int idx, float*& pa, float*& pb) {
    const int ne_ = (int)__ldcg(ctl_ + 2), mpad_ = 8 * MT;
    float* buf_ = (float*)(ctl_ + ((8 + 2 * ne_ + 3) & ~3));
    const int ln = idx & 31, i = (idx >> 5) % MT, r = (idx >> 5) / MT, tok = 8 * i + 2 * (ln & 3), row = (strip + r) * 16 + (ln >> 2);
    pa = buf_ + (size_t)row * mpad_ + tok; pb = buf_ + (size_t)(row + 8) * mpad_ + tok;
  };
  auto ext_copy = [&]() {
    for (int idx = lane; idx < NI; idx += 32) {
      float *pa, *pb; ext_slice(idx, pa, pb);
      const uint32_t d = (uint32_t)__cvta_generic_to_shared(&ext_c[idx]);
      asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(d), "l"(pa) : "memory");
      asm volatile("cp.async.ca.shared.global [%0], [%1], 8;" :: "r"(d + 8), "l"(pb) : "memory");
    }
    asm volatile("cp.async.commit_group;" ::: "memory");
  };
  auto ext_finish = [&]() {
    asm volatile("cp.async.wait_all;" ::: "memory");
    for (int idx = lane; idx < NI; idx += 32) {
      float *pa, *pb; ext_slice(idx, pa, pb);
      __stcg((float2*)pa, make_float2(0.f, 0.f)); __stcg((float2*)pb, make_float2(0.f, 0.f));
    }
    __syncwarp();
    if (lane == 0) ext_old = atomicAdd(ctl_ + 1, 1u);
  };
  auto ext_fetch = [&](bool block) {
    if constexpr (EXT_) {
      if (warp != 0 || rank != 0 || ext_st == 3) return;
      if (block) {
        if (ext_st < 2) {
          do { asm volatile("ld.acquire.gpu.global.u32 %0, [%1];" : "=r"(ext_f) : "l"(ctl_) : "memory"); } while (ext_f < (uint32_t)EXT_E);
          ext_copy();
        }
        ext_finish();
        ext_st = 3;
        return;
      }
      if (ext_st == 0) { asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(ext_f) : "l"(ctl_) : "memory"); ext_st = 1; return; }
      if (ext_st == 1) {
        if (ext_f >= (uint32_t)EXT_E) { ext_copy(); ext_st = 2; }
        else asm volatile("ld.relaxed.gpu.global.u32 %0, [%1];" : "=r"(ext_f) : "l"(ctl_) : "memory");
        return;
      }
      ext_finish(); ext_st = 3;
    }
  };
''' + src[b:]
rep("kf<<<strips_ / wr_ + ((opt_ & 268435456) ? 4 : 0), wk * wr_ * 32", "kf<<<strips_ / wr_ + ((opt_ & 268435456) ? 8 : 0), wk * wr_ * 32")
rep("lc.gridDim = dim3((unsigned)(strips / wr_ * cs + ((opt_ & 268435456) ? 4 * cs : 0)));", "lc.gridDim = dim3((unsigned)(strips / wr_ * cs + ((opt_ & 268435456) ? 8 * cs : 0)));")
rep("    blk[:5] = torch.tensor([0, 0, ne, 4 * CS, 8 * MT])", "    blk[:5] = torch.tensor([0, 0, ne, 8 * CS, 8 * MT])")
# drop EXT candidates built on CP > 0 codes (code bits 3-4)
k = src.index("\nCANDS = {")
e = src.index("\n}\n", k)
cd = ast.literal_eval(src[k + len("\nCANDS = "):e + 2])
drop = []
for key, lst in cd.items():
    keep = []
    for ch in lst:
        if ch[0] == 'rd' and len(ch) > 5 and (ch[5] >> 42) & 1 and (ch[5] >> 3) & 3:
            drop.append((key, ch)); continue
        keep.append(ch)
    cd[key] = keep
lines = ["CANDS = {"] + [f"    {kk!r}: {vv!r}," for kk, vv in sorted(cd.items())] + ["}"]
src = src[:k + 1] + "\n".join(lines) + src[e + 2:]
for key, ch in drop:
    kuc = {(2, 2, 8, 1): 16, (1, 1, 16, 1): 8, (2, 2, 4, 1): 16}[ch[1:5]]
    rep(f'RDX({ch[1]}, {ch[2]}, {ch[3]}, {ch[4]}, {kuc}, {ch[5]}) ', '')
open('scratch/runs31/sub_v115ext2.py', 'w').write(src)
print(len(src), 'dropped', drop)
