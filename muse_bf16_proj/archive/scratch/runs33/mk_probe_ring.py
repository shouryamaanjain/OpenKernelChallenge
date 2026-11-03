# [diag] ring probes for the H200 (timing only; the submission itself is unchanged): does a TMA bulk ring pay a start /
# stream penalty there that per-thread cp.async or an LDG first chunk avoids? (H100: scratch/runs33/tmaring.py,
# ringprod.py.) At the end of prepare():
#   [diag] trs <NCH>x<CB>K <mode>: judge-style us | chunk 0 median | all chunks max   (prologue burst, 132 CTAs)
#   [diag] rps <MB> MB <NS>x<CB>K: TMA / cp.async warp / cp.async prologue + TMA   (steady-state W ring, judge-style us)
#   python3 scratch/runs33/mk_probe_ring.py <src.py> <dst.py> <module>
import re, sys
SRC, DST, MOD = sys.argv[1:4]
s = open(SRC).read()
def sub1(old, new):
    global s
    assert s.count(old) == 1, (s.count(old), old[:80])
    s = s.replace(old, new)
CU = r'''// ---- [diag] ring probes (scratch/runs33/mk_probe_ring.py), timing only ----
namespace pring {
__device__ __forceinline__ long long gt() { long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t; }
__device__ __forceinline__ void mwaitp(uint32_t b, uint32_t par) {
  asm volatile("{ .reg .pred P; W_%=: mbarrier.try_wait.parity.shared::cta.b64 P, [%0], %1; @!P bra W_%=; }" :: "r"(b), "r"(par) : "memory");
}
__device__ __forceinline__ void tma1(uint32_t dst, const void* src, uint32_t bytes, uint32_t bar) {
  asm volatile("cp.async.bulk.shared::cluster.global.mbarrier::complete_tx::bytes [%0], [%1], %2, [%3];"
               :: "r"(dst), "l"(src), "r"(bytes), "r"(bar) : "memory");
}
// prologue burst: MODE 0 TMA per chunk | 1 per-thread cp.async | 2 LDG chunk 0 + TMA rest | 4 cp.async chunk 0 (noinc) + TMA rest
// | 5 TMA with a small (8 KB) chunk 0 | 6 TMA chunk 0, 300 ns stagger, then the rest
template <int MODE>
__global__ void __launch_bounds__(256, 1) tr(const char* __restrict__ w, int nch, int cb, long long* ts, uint4* sink) {
  extern __shared__ __align__(1024) unsigned char sm[];
  __shared__ __align__(8) unsigned long long bar[32];
  const long long t0 = gt();
  const char* p = w + (size_t)blockIdx.x * nch * cb;
  const uint32_t d = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t b0 = (uint32_t)__cvta_generic_to_shared(&bar[0]);
  const int tid = threadIdx.x, n16 = cb / 16;
  uint4 acc = make_uint4(0u, 0u, 0u, 0u);
  long long t1 = 0, t2 = 0;
  if (MODE == 1) {
    for (int c = 0; c < nch; c++) {
      for (int i = tid; i < n16; i += 256)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + (uint32_t)(c * cb + i * 16)), "l"(p + (size_t)c * cb + i * 16) : "memory");
      asm volatile("cp.async.commit_group;" ::: "memory");
    }
    if (nch == 1) asm volatile("cp.async.wait_group 0;" ::: "memory");
    else if (nch == 4) asm volatile("cp.async.wait_group 3;" ::: "memory");
    else if (nch == 8) asm volatile("cp.async.wait_group 7;" ::: "memory");
    else asm volatile("cp.async.wait_group 15;" ::: "memory");
    __syncthreads();
    if (tid == 0) t1 = gt();
    asm volatile("cp.async.wait_group 0;" ::: "memory");
    __syncthreads();
    if (tid == 0) t2 = gt();
  } else {
    if (tid == 0) {
      for (int c = 0; c < nch; c++) asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(b0 + 8 * c), "r"(MODE == 4 && c == 0 ? 256 : 1));
      asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
    }
    __syncthreads();
    uint4 r[8];
    if (MODE == 2) {
#pragma unroll
      for (int j = 0; j < 8; j++) { const int i = tid + j * 256; r[j] = i < n16 ? __ldg((const uint4*)p + i) : make_uint4(0u, 0u, 0u, 0u); }
    }
    if (MODE == 4) {
      for (int i = tid; i < n16; i += 256)
        asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + (uint32_t)(i * 16)), "l"(p + i * 16) : "memory");
      asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(b0) : "memory");
    }
    if (tid == 0) {
      for (int c = (MODE == 0 || MODE >= 5 ? 0 : 1); c < nch; c++) {
        const uint32_t by = (MODE == 5 && c == 0) ? 8192u : (uint32_t)cb;
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(b0 + 8 * c), "r"(by) : "memory");
        tma1(d + c * cb, p + (size_t)c * cb, by, b0 + 8 * c);
        if (MODE == 6 && c == 0) __nanosleep(300);
      }
    }
    if (MODE == 2) {
#pragma unroll
      for (int j = 0; j < 8; j++) { acc.x ^= r[j].x; acc.y += r[j].y; acc.z ^= r[j].z; acc.w += r[j].w; }
      __syncthreads();
    } else {
      mwaitp(b0, 0);
    }
    if (tid == 0) t1 = gt();
    for (int c = 1; c < nch; c++) mwaitp(b0 + 8 * c, 0);
    if (tid == 0) t2 = gt();
  }
  for (int i = tid; i < nch * n16; i += 256 * 16) { const uint4 v = ((const uint4*)sm)[i]; acc.x ^= v.x; acc.y += v.y; }
  if (acc.x == 0x9E3779B9u) sink[tid] = acc;
  __syncthreads();
  if (tid == 0) { ts[blockIdx.x * 4] = t0; ts[blockIdx.x * 4 + 1] = t1; ts[blockIdx.x * 4 + 2] = t2; ts[blockIdx.x * 4 + 3] = gt(); }
}
// steady-state ring: warp 4 producer (P 0 TMA | 1 cp.async warp + noinc | 2 cp.async prologue + TMA), warps 0-3 consumers
template <int P>
__global__ void __launch_bounds__(160, 1) rp(const char* __restrict__ w, int nch, int cb, int ns, long long* ts, uint4* sink) {
  extern __shared__ __align__(1024) unsigned char sm[];
  __shared__ __align__(8) unsigned long long bar[64];
  const long long t0 = gt();
  const char* p = w + (size_t)blockIdx.x * nch * cb;
  const uint32_t d = (uint32_t)__cvta_generic_to_shared(sm);
  const uint32_t fb = (uint32_t)__cvta_generic_to_shared(&bar[0]), eb = fb + 8 * 32;
  const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31, n16 = cb / 16;
  if (tid == 0) {
    for (int s = 0; s < ns; s++) {
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(fb + 8 * s), "r"(P == 0 ? 1 : 32));
      asm volatile("mbarrier.init.shared::cta.b64 [%0], %1;" :: "r"(eb + 8 * s), "r"(4));
    }
    asm volatile("fence.mbarrier_init.release.cluster;" ::: "memory");
  }
  __syncthreads();
  long long t1 = 0;
  if (warp == 4) {
    for (int j = 0; j < nch; j++) {
      const int s = j % ns;
      if (j >= ns) mwaitp(eb + 8 * s, ((j / ns) - 1) & 1);
      const bool cpa = P == 1 || (P == 2 && j < ns);
      if (cpa) {
        for (int i = lane; i < n16; i += 32)
          asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(d + (uint32_t)(s * cb + i * 16)), "l"(p + (size_t)j * cb + i * 16) : "memory");
        asm volatile("cp.async.mbarrier.arrive.noinc.shared::cta.b64 [%0];" :: "r"(fb + 8 * s) : "memory");
      } else if (lane == 0) {
        if (P == 2) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0], 31;" :: "r"(fb + 8 * s) : "memory");
        asm volatile("mbarrier.arrive.expect_tx.shared::cta.b64 _, [%0], %1;" :: "r"(fb + 8 * s), "r"((uint32_t)cb) : "memory");
        tma1(d + s * cb, p + (size_t)j * cb, (uint32_t)cb, fb + 8 * s);
      }
      __syncwarp();
    }
  } else {
    uint4 acc = make_uint4(0u, 0u, 0u, 0u);
    for (int j = 0; j < nch; j++) {
      const int s = j % ns;
      mwaitp(fb + 8 * s, (j / ns) & 1);
      if (j == 0 && tid == 0) t1 = gt();
      const uint4* q = (const uint4*)(sm + s * cb);
      for (int i = tid; i < n16; i += 128) { const uint4 v = q[i]; acc.x ^= v.x; acc.y += v.y; acc.z ^= v.z; acc.w += v.w; }
      __syncwarp();
      if (lane == 0) asm volatile("mbarrier.arrive.shared::cta.b64 _, [%0];" :: "r"(eb + 8 * s) : "memory");
    }
    if (acc.x == 0x9E3779B9u) sink[tid] = acc;
  }
  __syncthreads();
  if (tid == 0) { ts[blockIdx.x * 3] = t0; ts[blockIdx.x * 3 + 1] = t1; ts[blockIdx.x * 3 + 2] = gt(); }
}
}  // namespace pring
void pring_tr(torch::Tensor w, int64_t grid, int64_t nch, int64_t cb, int64_t mode, torch::Tensor ts, torch::Tensor sink) {
  TORCH_CHECK(nch >= 1 && nch <= 16 && nch * cb <= 200 * 1024 && cb % 16 == 0 && cb <= 32 * 1024 && w.numel() >= grid * nch * cb, "pring_tr");
  const int smem = (int)(nch * cb);
  auto st = at::cuda::getCurrentCUDAStream();
#define PTRM(md) if (mode == md) { auto kf = pring::tr<md>; cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024); \
    kf<<<(unsigned)grid, 256, smem, st>>>((const char*)w.data_ptr(), (int)nch, (int)cb, (long long*)ts.data_ptr(), (uint4*)sink.data_ptr()); return; }
  PTRM(0) PTRM(1) PTRM(2) PTRM(4) PTRM(5) PTRM(6)
  TORCH_CHECK(false, "pring_tr mode");
}
void pring_rp(torch::Tensor w, int64_t grid, int64_t nch, int64_t cb, int64_t ns, int64_t prod, torch::Tensor ts, torch::Tensor sink) {
  TORCH_CHECK(ns >= 1 && ns <= 32 && nch >= ns && ns * cb <= 200 * 1024 && cb % 16 == 0 && w.numel() >= grid * nch * cb, "pring_rp");
  const int smem = (int)(ns * cb);
  auto st = at::cuda::getCurrentCUDAStream();
#define PRPM(pp) if (prod == pp) { auto kf = pring::rp<pp>; cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, 200 * 1024); \
    kf<<<(unsigned)grid, 160, smem, st>>>((const char*)w.data_ptr(), (int)nch, (int)cb, (int)ns, (long long*)ts.data_ptr(), (uint4*)sink.data_ptr()); return; }
  PRPM(0) PRPM(1) PRPM(2)
  TORCH_CHECK(false, "pring_rp prod");
}

'''
sub1('''// ---- occ (scratch/occ): cluster co-residency''', CU + '''// ---- occ (scratch/occ): cluster co-residency''')
sub1('''std::vector<int64_t> occ_info(int64_t threads, int64_t smem);''', '''std::vector<int64_t> occ_info(int64_t threads, int64_t smem);
void pring_tr(torch::Tensor w, int64_t grid, int64_t nch, int64_t cb, int64_t mode, torch::Tensor ts, torch::Tensor sink);
void pring_rp(torch::Tensor w, int64_t grid, int64_t nch, int64_t cb, int64_t ns, int64_t prod, torch::Tensor ts, torch::Tensor sink);''')
sub1('''"mq_run", "wqxp_run", "occ_info"],''', '''"mq_run", "wqxp_run", "occ_info", "pring_tr", "pring_rp"],''')
HOOK = r'''

def _ring_diag(dev):
    """[diag] trs / rps: TMA vs cp.async vs LDG-first ring starts and producers on the judge's GPU (timing only)."""
    import statistics
    ext = _get_ext()
    G = 132
    fl = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    buf = torch.empty(52 << 20, dtype=torch.uint8, device=dev)
    ts = torch.zeros(G * 4, dtype=torch.int64, device=dev)
    sink = torch.zeros(4096, dtype=torch.int32, device=dev)
    z = torch.zeros(1, device=dev)
    gz = _graph(lambda: z.add_(1))

    def run(graphs, reps, stamp):
        res = {k: ([], [], []) for k in graphs}
        tz = []
        keys = list(graphs)
        for r in range(reps):
            for k in (keys if r % 2 == 0 else keys[::-1]) + [None]:
                fl.sum(); ts.zero_()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); (gz if k is None else graphs[k]).replay(); b.record(); torch.cuda.synchronize()
                t = a.elapsed_time(b) * 1e3
                if k is None:
                    tz.append(t)
                    continue
                res[k][0].append(t)
                if stamp:
                    v = ts.view(G, 4).double() if stamp == 4 else ts[:G * 3].view(G, 3).double()
                    s0 = v[:, 0].min()
                    res[k][1].append(float(((v[:, 1] - s0) / 1e3).median()))
                    res[k][2].append(float(((v[:, 2] - s0) / 1e3).max()))
        fz = statistics.median(tz)
        return {k: (statistics.median(res[k][0]) - fz, statistics.median(res[k][1]) if res[k][1] else 0.0,
                    statistics.median(res[k][2]) if res[k][2] else 0.0) for k in graphs}

    TRN = {0: "TMA", 1: "cpasync", 2: "LDGc0+TMA", 4: "cpac0+TMA", 5: "TMAc0=8K", 6: "TMAstag300"}
    for nch, cb in ((1, 12 << 10), (16, 12 << 10), (4, 32 << 10)):
        try:
            gs = {md: _graph(lambda md=md: ext.pring_tr(buf, G, nch, cb, md, ts, sink)) for md in TRN}
            r = run(gs, 41, 4)
            print(f"[diag] trs {nch}x{cb >> 10}K: " + " | ".join(f"{TRN[md]} {r[md][0]:.2f} c0 {r[md][1]:.2f} all {r[md][2]:.2f}" for md in TRN), flush=True)
            del gs
        except Exception as e:
            print(f"[diag] trs {nch}x{cb >> 10}K failed: {str(e)[:120]}", flush=True)
    PN = {0: "TMA", 1: "cpaW", 2: "cpaPro+TMA"}
    for mb in (28, 50):
        for ns, cb in ((16, 6 << 10), (8, 12 << 10), (4, 24 << 10), (2, 48 << 10)):
            try:
                nch = max(ns, round((mb << 20) / (G * cb)))
                gs = {pp: _graph(lambda pp=pp: ext.pring_rp(buf, G, nch, cb, ns, pp, ts, sink)) for pp in PN}
                r = run(gs, 41, 3)
                print(f"[diag] rps {mb}MB {ns}x{cb >> 10}K: " + " | ".join(f"{PN[pp]} {r[pp][0]:.2f} c0 {r[pp][1]:.2f}" for pp in PN), flush=True)
                del gs
            except Exception as e:
                print(f"[diag] rps {mb} {ns}x{cb >> 10}K failed: {str(e)[:120]}", flush=True)
    del buf, fl
'''
i = s.index('\ndef prepare(')
s = s[:i] + HOOK + s[i:]
sub1('''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    return st
''', '''        print(f"[occ] failed: {str(_e)[:80]}", flush=True)
    try:   # [diag] ring probes (timing only)
        _ring_diag(weights["qkv_gate"].device)
    except Exception as _e:
        print(f"[diag] ring failed: {str(_e)[:120]}", flush=True)
    return st
''')
mods = re.findall(r'load_inline\("(muse_proj_[A-Za-z0-9_]+)"', s)
assert len(set(mods)) == 1, mods
s = s.replace(f'load_inline("{mods[0]}"', f'load_inline("{MOD}"')
open(DST, 'w').write(s)
print(SRC, '->', DST, len(s.encode()), 'bytes')
