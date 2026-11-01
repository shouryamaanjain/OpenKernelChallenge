# Build scratch/runs31/probe_pfa.py = sub_v119pf (v118u + PFA twins) + rd per-CTA timelines ([rdtl] lines, -DRD_TL
# -DRD_TL3) of the tuner's rd picks and of the PFA twin of each pick (qkv m = 1 / 8 / 16, o m = 1 / 8 / 16,
# unpooler m = 1 / 8): does a t = 0 L2 prefetch of every unit turn the qkv DRAM-latency chain into an L2 chain on the H200?
import re
SRC, DST = 'scratch/runs31/sub_v119pf.py', 'scratch/runs31/probe_pfa.py'
src = open(SRC).read()
n0 = len(src)

def sub1(old, new):
    global src
    assert src.count(old) == 1, (src.count(old), old[:100])
    src = src.replace(old, new)

sub1('load_inline("muse_proj_v119pf"', 'load_inline("muse_proj_pfa1"')
sub1('"-DRD_ESR=16", "-DRRC_POST"]', '"-DRD_ESR=16", "-DRRC_POST", "-DRD_TL", "-DRD_TL3"]')
sub1('functions=["sk15_run",', 'functions=["rd_tl_get", "sk15_run",')
sub1('std::vector<int64_t> occ_info(int64_t threads, int64_t smem);',
     'std::vector<int64_t> occ_info(int64_t threads, int64_t smem);\ntorch::Tensor rd_tl_get(int64_t n);')
HOOK = r'''
RD_TLS = [("qkv_gate", 1), ("qkv_gate", 8), ("qkv_gate", 16), ("o", 1), ("o", 8), ("o", 16), ("unpooler", 1), ("unpooler", 8)]
PFA_BIT = 1 << 44


def _rd_timelines(st, weights):
    """[rdtl] H200 diagnostic: rd per-CTA globaltimer timelines (us from the first CTA start, min/median/p90/max over
    CTAs, median over 5 cold-L2 runs): 0 start, 1 first ST group done, 2 loop end, 3 partials in smem, 4 end; per
    number of CTAs sharing the SM. For every rd pick: the pick and its PFA twin (code bit 44) or base."""
    import collections
    ext = _get_ext()
    dev = weights["qkv_gate"].device
    fl = torch.empty(64 << 20, dtype=torch.float32, device=dev)
    todo = []
    for (l, m) in RD_TLS:
        ch = st["choice"].get((l, m))
        if ch is None or ch[0] != "rd":
            print(f"[rdtl] {l} m={m}: pick {ch} is not rd", flush=True)
            continue
        tw = ch[:5] + (ch[5] ^ PFA_BIT,)
        todo += [(l, m, ch), (l, m, tw)]
    for (layer, m, ch) in todo:
        try:
            if (layer, ch) not in st["plans"] and (layer + "_s", ch) not in st["plans"]:
                print(f"[rdtl] {layer} m={m}: {ch} has no plan here", flush=True)
                continue
            N, K = weights[layer].shape
            n = 1024 if (layer == "unpooler" and m <= 8) else N
            x = torch.randn(m, K, device=dev).to(torch.bfloat16)
            out = torch.empty(m, n, device=dev, dtype=torch.bfloat16)
            runs = []
            for rep in range(6):
                before = ext.rd_tl_get(16384).view(16384, 8).clone()
                fl.sum(); torch.cuda.synchronize()
                _run(st, layer, ch, x, out); torch.cuda.synchronize()
                after = ext.rd_tl_get(16384).view(16384, 8)
                if rep == 0:
                    continue
                sel = (after[:, 0] != before[:, 0]) & (after[:, 0] > 0)
                runs.append(after[sel].double())
            G = min(r.shape[0] for r in runs)
            runs = [r[:G] for r in runs]
            sm = runs[-1][:, 5].long()
            cols = [0, 1, 2, 3, 4, 6]
            rel = torch.stack([(r[:, cols] - r[:, 0].min()) / 1e3 for r in runs]).median(dim=0).values
            cnt = collections.Counter(sm.tolist())
            per = torch.tensor([cnt[int(s)] for s in sm])
            def q(v):
                return "/".join(f"{v.quantile(z).item():.2f}" for z in (0.0, 0.5, 0.9, 1.0))
            pf = "PFA" if (ch[5] >> 44) & 1 else "base"
            byc = " ".join(f"{c}:{int((per == c).sum())}:{q(rel[per == c, 4])}" for c in sorted(set(per.tolist())))
            print(f"[rdtl] {layer} m={m} {pf} {ch[1:5]} first {q(rel[:, 1])} | loopend {q(rel[:, 2])} | end {q(rel[:, 4])} | end by CTAs/SM {byc}", flush=True)
        except Exception as e:
            print(f"[rdtl] {layer} m={m} {ch} failed: {str(e)[:200]}", flush=True)


_SMSP_SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void __launch_bounds__(512, 1) kstream(const uint4* __restrict__ w, long long nchunk, long long* __restrict__ tl, unsigned* __restrict__ sink) {
  extern __shared__ uint4 sm[];
  long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  const int G = gridDim.x, b = blockIdx.x, t = threadIdx.x;
  uint4 a = make_uint4(0, 0, 0, 0);
  // chunk = 8 KB = 512 x 16 B: one LDG.128 per thread per chunk, 4 chunks in flight per thread
  for (long long c = b; c < nchunk; c += 4LL * G) {
    uint4 v[4];
#pragma unroll
    for (int u = 0; u < 4; u++) {
      const long long cc = c + (long long)u * G;
      v[u] = cc < nchunk ? __ldcs(w + cc * 512 + t) : make_uint4(0, 0, 0, 0);
    }
#pragma unroll
    for (int u = 0; u < 4; u++) { a.x ^= v[u].x; a.y ^= v[u].y; a.z ^= v[u].z; a.w ^= v[u].w; }
  }
  sm[t] = a;
  __syncthreads();
  long long t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  if (t == 0) { tl[b * 4] = t0; tl[b * 4 + 1] = t1; tl[b * 4 + 2] = smid; }
  if ((a.x ^ a.y ^ a.z ^ a.w) == 0x12345678u) sink[0] = 1;
}
__device__ __forceinline__ void mbar_init(unsigned bar, int c) { asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(bar), "r"(c)); }
__device__ __forceinline__ void mbar_wait(unsigned bar, unsigned ph) { asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(bar), "r"(ph) : "memory"); }
__global__ void __launch_bounds__(512, 1) ktma(const unsigned char* __restrict__ w, long long nchunk, long long* __restrict__ tl, unsigned* __restrict__ sink, int CB) {
  extern __shared__ __align__(128) unsigned char smb[];
  __shared__ __align__(8) unsigned long long full[2], empty[2];
  long long t0; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t0));
  unsigned smid; asm volatile("mov.u32 %0, %%smid;" : "=r"(smid));
  const int G = gridDim.x, b = blockIdx.x, t = threadIdx.x;
  const unsigned sb = (unsigned)__cvta_generic_to_shared(smb);
  const unsigned fb = (unsigned)__cvta_generic_to_shared(full), eb = (unsigned)__cvta_generic_to_shared(empty);
  if (t == 0) { for (int i = 0; i < 2; i++) { mbar_init(fb + 8 * i, 1); mbar_init(eb + 8 * i, 512); } asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory"); }
  __syncthreads();
  // CTA b streams chunks b, b + G, ... (CB bytes each: step-major), 2 slots
  long long nmine = (nchunk - b + G - 1) / G;
  auto issue = [&](long long j) {
    const int s = (int)(j & 1);
    asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb + 8 * s), "r"(CB) : "memory");
    asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];" :: "r"(sb + s * CB), "l"(w + (b + j * G) * (long long)CB), "r"(CB), "r"(fb + 8 * s) : "memory");
  };
  if (t == 0) { for (long long j = 0; j < 2 && j < nmine; j++) issue(j); }
  uint4 a = make_uint4(0, 0, 0, 0);
  for (long long j = 0; j < nmine; j++) {
    const int s = (int)(j & 1);
    mbar_wait(fb + 8 * s, (unsigned)((j >> 1) & 1));
    const uint4* q = (const uint4*)(smb + s * CB);
    for (int i = t; i < CB / 16; i += 512) { uint4 v = q[i]; a.x ^= v.x; a.y ^= v.y; a.z ^= v.z; a.w ^= v.w; }
    asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(eb + 8 * s) : "memory");
    if (t == 0 && j + 2 < nmine) { mbar_wait(eb + 8 * s, (unsigned)((j >> 1) & 1)); issue(j + 2); }
  }
  __syncthreads();
  long long t1; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t1));
  if (t == 0) { tl[b * 4] = t0; tl[b * 4 + 1] = t1; tl[b * 4 + 2] = smid; }
  if ((a.x ^ a.y ^ a.z ^ a.w) == 0x12345678u) sink[0] = 1;
}
void run_tma(torch::Tensor w, torch::Tensor tl, torch::Tensor sink, int64_t G, int64_t CB) {
  const long long nchunk = w.numel() / CB;
  cudaFuncSetAttribute(ktma, cudaFuncAttributeMaxDynamicSharedMemorySize, 2 * (int)CB);
  ktma<<<(int)G, 512, 2 * (int)CB, at::cuda::getCurrentCUDAStream()>>>((const unsigned char*)w.data_ptr(), nchunk, (long long*)tl.data_ptr(), (unsigned*)sink.data_ptr(), (int)CB);
}
void run(torch::Tensor w, torch::Tensor tl, torch::Tensor sink, int64_t G) {
  const long long nchunk = w.numel() / 8192;
  cudaFuncSetAttribute(kstream, cudaFuncAttributeMaxDynamicSharedMemorySize, 150 * 1024);
  kstream<<<(int)G, 512, 150 * 1024, at::cuda::getCurrentCUDAStream()>>>((const uint4*)w.data_ptr(), nchunk, (long long*)tl.data_ptr(), (unsigned*)sink.data_ptr());
}
"""


def _sm_speed(st, weights):
    """[smsp] H200 diagnostic: per-SM end times of equal-work streams (132 CTAs, 1 per SM; 50 MB; 40 cold-L2 runs) for
    LDG / TMA 48 KB / TMA 24 KB: per-run spread, per-SM mean range, split-half correlation, slowest SMs."""
    from torch.utils.cpp_extension import load_inline
    ext = load_inline("smspeed_h200", cpp_sources="void run(torch::Tensor w, torch::Tensor tl, torch::Tensor sink, int64_t G); void run_tma(torch::Tensor w, torch::Tensor tl, torch::Tensor sink, int64_t G, int64_t CB);",
                      cuda_sources=_SMSP_SRC, functions=["run", "run_tma"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    dev = weights["qkv_gate"].device
    G = torch.cuda.get_device_properties(dev).multi_processor_count
    CBX = 48 * 1024 * 132
    nbytes = (50 << 20) // CBX * CBX   # equal chunk counts per CTA for both chunk sizes (48 KB / 24 KB)
    w = torch.randint(0, 255, (nbytes,), dtype=torch.uint8, device=dev)
    fl = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    tl = torch.zeros(G * 4, dtype=torch.int64, device=dev)
    sink = torch.zeros(4, dtype=torch.int32, device=dev)
    for mode in ("ldg", "tma48", "tma24"):
        E = []
        for r in range(42):
            fl.add_(1.0); torch.cuda.synchronize()
            if mode == "ldg": ext.run(w, tl, sink, G)
            else: ext.run_tma(w, tl, sink, G, int(mode[3:]) * 1024)
            torch.cuda.synchronize()
            if r < 2: continue
            v = tl.view(G, 4).cpu()
            e = (v[:, 1] - v[:, 0].min()).double() / 1e3
            row = torch.full((G,), float("nan"), dtype=torch.float64)
            row[v[:, 2].long()] = e - e.median()
            E.append(row)
        E = torch.stack(E)
        mean = E.nanmean(dim=0); h = E.shape[0] // 2
        m1, m2 = E[:h].nanmean(dim=0), E[h:].nanmean(dim=0)
        ok = ~(m1.isnan() | m2.isnan())
        c = float(torch.corrcoef(torch.stack([m1[ok], m2[ok]]))[0, 1])
        spread = float(E.nan_to_num(-1e9).max(dim=1).values.median())
        order = torch.argsort(mean.nan_to_num(-1e9))
        print(f"[smsp] {mode} 50MB: spread {spread:.2f} us, per-SM mean {float(mean[~mean.isnan()].min()):+.2f}..{float(mean[~mean.isnan()].max()):+.2f}, split-half r {c:.2f}; slowest " + " ".join(f"{int(i)}:{float(mean[i]):+.2f}" for i in order[-10:]), flush=True)

'''
i = src.index('\ndef prepare(')
src = src[:i] + '\n' + HOOK + src[i:]
sub1('''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
''', '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:
        _rd_timelines(st, weights)
    except Exception as _e:
        print(f"[rdtl] failed: {str(_e)[:120]}", flush=True)
    try:
        _sm_speed(st, weights)
    except Exception as _e:
        print(f"[smsp] failed: {str(_e)[:160]}", flush=True)
    return st
''')
open(DST, 'w').write(src)
print(SRC, '->', DST, n0, len(src))
