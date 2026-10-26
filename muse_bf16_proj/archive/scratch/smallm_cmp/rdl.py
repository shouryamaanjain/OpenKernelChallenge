# Our rd kernel (src/rd.cu device code) with a torch-free launcher (raw pointers, pybind11 only, so the build is
# fast) that instantiates exactly the configs being compared (any rd_run code, clusters, WR > 1), plus the host-side
# packing for those configs. Prefixed p40r_ so it can be pasted into a probe copy of a submission.
import hashlib
import torch
from torch.utils.cpp_extension import load_inline


def p40r_code(d9=1, xj=0, occ=0, cp=0, kuc=1, noop=0, late=0, owner=0, ne=0, wr=1, ob=0, opd=0, neop=0):
    """rd_run code bits (see rd::code_* in src/rd.cu). xj: 0 off, 1 x after the decode, 2 x before the decode,
    3 x after the next-early weight loads; opd: order point after the decode; neop: no escape-load order point."""
    c = d9 | ((1 if xj else 0) << 1) | (occ << 2) | (cp << 3) | (kuc << 5) | (noop << 6) | (late << 7) | (owner << 8)
    c |= (ne << 9) | ((1 if xj == 2 else 0) << 10) | ({1: 0, 2: 1, 4: 2, 8: 3}[wr] << 11) | (ob << 13)
    c |= ((1 if xj == 3 else 0) << 17) | (opd << 18) | (neop << 19)
    return c


def p40r_wr(code):
    return 1 << ((code >> 11) & 3)


_P40R_LAUNCH = r"""
// query 0 launches (0 ok); 2 regs * 1000 + local bytes; 3 resident CTAs per SM; 5 dynamic smem bytes;
// 6 max active clusters (CS > 1) or CTAs per SM
template <int MT, int ST, int WK, int CS, int KUC, int CODE>
static int64_t p40r_t(int64_t w, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int KB, int base, int64_t stream, int query) {
  constexpr int WR = rd::code_wr(CODE), CP = rd::code_cp(CODE), OPT = rd::code_opt(CODE);
  auto kf = rd::kern<MT, ST, WK, CS, 1, CODE & 1, rd::code_xj(CODE), rd::code_ob(CODE, WK), CP, KUC, OPT, WR>;
  const int strips = N / 16;
  const int smem = rd::smem_bytes(MT, WK, CS, 1, CP, WR, OPT);
  cudaFuncAttributes fa;
  if (query == 2) { cudaFuncGetAttributes(&fa, kf); return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999); }
  if (query == 5) return smem;
  if (smem > 48 * 1024) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  if (query == 3) { int v = 0; cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kf, WK * WR * 32, smem); return v; }
  if (strips % WR) return -3;
  if (CODE & 32) { if (KB % (CS * WK) || KB / (CS * WK) != KUC) return -4; }
  const uint32_t b4 = (uint32_t)base * 0x01010101u;
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3((unsigned)(strips / WR * CS)); lc.blockDim = dim3(WK * WR * 32); lc.dynamicSmemBytes = smem;
  lc.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = CS; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = CS > 1 ? 1 : 0;
  if (query == 6) {
    int v = 0;
    cudaError_t e = CS > 1 ? cudaOccupancyMaxActiveClusters(&v, kf, &lc) : cudaOccupancyMaxActiveBlocksPerMultiprocessor(&v, kf, WK * WR * 32, smem);
    cudaGetLastError();
    return e == cudaSuccess ? v : -11;
  }
  cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w, (const __nv_bfloat16*)x, (__nv_bfloat16*)out, (const uint32_t*)esc, m, N, K, KB, b4);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
int64_t p40r_rd(int inst, int64_t w, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int KB, int base, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
"""
P40R_DECL = ('int64_t p40r_rd(int inst, int64_t w, int64_t x, int64_t out, int64_t esc, int m, int N, int K, int KB, '
             'int base, int64_t stream, int query);\n')


def p40r_source(rd_cu, instances):
    """Torch-free device code of src/rd.cu (namespace rd) + the launcher for instances (MT, ST, WK, CS, KUC, code)."""
    end = rd_cu.index('}  // namespace rd')
    body = rd_cu[:end] + '}  // namespace rd\n'
    body = body.replace('#include <torch/extension.h>', '#include <cuda_runtime.h>\n#include <algorithm>')
    body = body.replace('#include <ATen/cuda/CUDAContext.h>', '')
    cases = '\n'.join(f'    case {i}: return p40r_t<{mt}, {st}, {wk}, {cs}, {kuc}, {code}>(w, x, out, esc, m, N, K, KB, base, stream, query);'
                      for i, (mt, st, wk, cs, kuc, code) in enumerate(instances))
    return '#define RD_ER4\n#define D9_LAYOUT\n' + body + _P40R_LAUNCH.replace('@@CASES@@', cases)


def p40r_build(rd_cu, instances, name):
    src = p40r_source(rd_cu, instances)
    nm = name + '_' + hashlib.sha256(src.encode()).hexdigest()[:10]
    return load_inline(nm, '#include <pybind11/pybind11.h>\n#include <stdint.h>\n' + P40R_DECL, cuda_sources=src,
                       functions=['p40r_rd'], extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'],
                       no_implicit_headers=True, with_pytorch_error_handling=False, verbose=False)


def p40r_launch(ext, inst_id, ust, x, out, esc, KB, base, query=0):
    m, K = x.shape
    return ext.p40r_rd(inst_id, ust.data_ptr(), x.data_ptr(), out.data_ptr(), esc.data_ptr(), m, out.shape[1], K, KB, base,
                       torch.cuda.current_stream().cuda_stream, query)


def p40r_units(units, S, KB, WK, CS, WR):
    """d9 units [S, KB, 1536] -> rd stream order [KU][S / WR * CS * WK * WR][1536]: global warp
    gw = ((sg CS + rank) WK + wk) WR + wr holds strip sg WR + wr, k-blocks rank KB / CS + wk KU + n."""
    KU = KB // CS // WK
    assert KU * CS * WK == KB and S % WR == 0
    return units[:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()


def p40r_records(S, KB, WK, CS, WR, rows, cols, hb, lb, records_fn):
    """RD_ER4 escape records (word0 only) for the WR-aware grid: [S / WR * CS * WK * WR, 32] int32.
    records_fn = the submission's _records(cta, w, n, rows, cols, hb, lb, G, NW)."""
    strip, kb = rows // 16, cols // 64
    kb0s = torch.tensor([(r * KB) // CS for r in range(CS + 1)])
    rank = torch.bucketize(kb, kb0s[1:], right=True)
    kb0 = kb0s[rank]
    KBc = kb0s[rank + 1] - kb0
    loc = kb - kb0
    wk = torch.zeros_like(loc)
    for q in range(1, WK):
        wk += (loc >= (q * KBc) // WK).long()
    n = loc - (wk * KBc) // WK
    cta = (strip // WR) * CS + rank
    warp = wk * WR + strip % WR
    return records_fn(cta, warp, n, rows, cols, hb, lb, (S // WR) * CS, WK * WR)[:, :, 0].contiguous()


# ---- our router kernel rd::rrt with its options (torch-free launcher) ----
_P40T_LAUNCH = r"""
// query 0 launches (0 ok); 2 regs * 1000 + local bytes; 6 max active clusters
template <int MT, int S, int WK, int P, int OPT>
static int64_t p40t_t(int64_t w, int64_t x, int64_t out, int m, int64_t stream, int query) {
  auto kf = rd::rrt<MT, S, WK, P, OPT>;
  const int smem = (WK * MT * 32 + (S - ((OPT & 8) ? 0 : 1)) * (MT * 32 / P)) * 16;
  cudaFuncAttributes fa;
  if (query == 2) { cudaFuncGetAttributes(&fa, kf); return fa.numRegs * 1000 + (int)std::min<size_t>(fa.localSizeBytes, 999); }
  static bool init = false;
  if (!init) { cudaFuncSetAttribute(kf, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); init = true; }
  cudaLaunchConfig_t lc = {};
  lc.gridDim = dim3(16 * S); lc.blockDim = dim3(WK * 32); lc.dynamicSmemBytes = smem; lc.stream = (cudaStream_t)stream;
  cudaLaunchAttribute at[1]; at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = S; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  lc.attrs = at; lc.numAttrs = 1;
  if (query == 6) { int v = 0; cudaError_t e = cudaOccupancyMaxActiveClusters(&v, kf, &lc); cudaGetLastError(); return e == cudaSuccess ? v : -11; }
  cudaLaunchKernelEx(&lc, kf, (const uint8_t*)w, (const __nv_bfloat16*)x, (float*)out, m, 256, 8192);
  return cudaGetLastError() == cudaSuccess ? 0 : -8;
}
int64_t p40t_rrt(int inst, int64_t w, int64_t x, int64_t out, int m, int64_t stream, int query) {
  switch (inst) {
@@CASES@@
    default: return -99;
  }
}
"""
P40T_DECL = 'int64_t p40t_rrt(int inst, int64_t w, int64_t x, int64_t out, int m, int64_t stream, int query);\n'


def p40t_source(instances):
    """launcher cases for rrt instances (MT, S, WK, P, OPT); append after p40r_source (which holds namespace rd)."""
    cases = '\n'.join(f'    case {i}: return p40t_t<{mt}, {s}, {wk}, {p}, {o}>(w, x, out, m, stream, query);'
                      for i, (mt, s, wk, p, o) in enumerate(instances))
    return _P40T_LAUNCH.replace('@@CASES@@', cases)


def p40t_launch(ext, inst_id, units, x, out, query=0):
    return ext.p40t_rrt(inst_id, units.data_ptr(), x.data_ptr(), out.data_ptr(), x.shape[0],
                        torch.cuda.current_stream().cuda_stream, query)


def p40t_units(bunits16, CS, WK, rank_major=False):
    """rrt units: bunits16 = stack([bf16_units(hi), bf16_units(lo)], 2).reshape(16, 256, 2048) (hi, lo of each k-block
    adjacent) -> [16 CS WK][2 KU][2048] plane-major, per-warp contiguous; CTA order strip-major (rank inner) or, for rrt
    OPT 4, rank-major (the public routertail's order)."""
    KU = 128 // CS // WK
    v = bunits16.view(16, CS, WK, 2 * KU, 32, 4, 16)
    perm = (1, 0, 2, 3, 5, 4, 6) if rank_major else (0, 1, 2, 3, 5, 4, 6)
    return v.permute(*perm).reshape(16 * CS * WK, 2 * KU, 2048).contiguous()
