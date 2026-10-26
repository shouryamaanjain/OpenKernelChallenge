GBIG_SRC = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
__device__ __forceinline__ void cpa16(unsigned dst, const void* src) { asm volatile("cp.async.cg.shared.global [%0], [%1], 16;" :: "r"(dst), "l"(src) : "memory"); }
__device__ __forceinline__ void cpa4(unsigned dst, const void* src) { asm volatile("cp.async.ca.shared.global [%0], [%1], 4;" :: "r"(dst), "l"(src) : "memory"); }
template <int D>   // tiles of 64 rows in flight
__global__ void __launch_bounds__(128) gbig(const int* pt, const unsigned char* kc, const unsigned char* vc, int max_pages, int chunk, int rowb, float* sink) {
  extern __shared__ __align__(16) unsigned char sm[];
  constexpr int ST = D + 1;
  unsigned char* tiles = sm;                       // [ST][64][256]
  int* idx = reinterpret_cast<int*>(sm + ST * 64 * 256);   // [2*ST][64]
  const int tid = threadIdx.x, b = blockIdx.y, q = blockIdx.x;
  const int* ptab = pt + (size_t)b * max_pages;
  const int p0 = q * chunk;
  const int ntiles = (min(chunk, max_pages - p0) + 63) / 64;
  const unsigned su = (unsigned)__cvta_generic_to_shared(sm);
  const unsigned iu = (unsigned)__cvta_generic_to_shared(idx);
  auto issue_idx = [&](int tl) { if (tl < ntiles && tid < 64) { int pos = p0 + tl * 64 + tid; cpa4(iu + ((tl % (2 * ST)) * 64 + tid) * 4, ptab + min(pos, max_pages - 1)); } };
  const int fc = tid & 7, rr = tid >> 3;
  auto issue_g = [&](int tl) {
    if (tl >= ntiles) return;
    const int* ir = idx + (tl % (2 * ST)) * 64;
    #pragma unroll
    for (int k = 0; k < 4; k++) {
      const int r = rr + 16 * k;
      int pg = ir[r]; pg = pg < 0 ? 0 : pg;
      const size_t off = (size_t)pg * rowb + fc * 16;
      const unsigned d = su + ((tl % ST) * 64 + r) * 256 + fc * 16;
      cpa16(d, kc + off); cpa16(d + 128, vc + off);
    }
  };
  for (int tl = 0; tl < 2 * D; tl++) issue_idx(tl);
  asm volatile("cp.async.commit_group;" ::: "memory");
  asm volatile("cp.async.wait_group 0;" ::: "memory");
  __syncthreads();
  for (int tl = 0; tl < D; tl++) { issue_g(tl); asm volatile("cp.async.commit_group;" ::: "memory"); }
  float acc = 0.f;
  for (int it = 0; it < ntiles; it++) {
    asm volatile("cp.async.wait_group %0;" :: "n"(D - 1) : "memory");
    __syncthreads();
    issue_g(it + D);
    issue_idx(it + 2 * D);
    asm volatile("cp.async.commit_group;" ::: "memory");
    acc += reinterpret_cast<const float*>(tiles + (it % ST) * 64 * 256)[tid];
  }
  if (acc == 1.2345f) sink[0] = acc;
}
__global__ void empty_k(float* x) { if (threadIdx.x == 1023) x[0] = 1.f; }
__global__ void ld1_k(const int* a, float* x) { if (threadIdx.x == 0 && blockIdx.x == 0) { int v = a[0]; if (v == 12345) x[0] = 1.f; } }
// launch-overhead probes: an empty kernel with grid g, block t, cluster size c (c = 0: no cluster attribute); mode 1: one dependent load
void run_empty(torch::Tensor x, torch::Tensor a, int64_t g, int64_t t, int64_t c, int64_t mode) {
  cudaLaunchConfig_t cfg = {};
  cfg.gridDim = dim3(g, 1, 1); cfg.blockDim = dim3(t, 1, 1); cfg.dynamicSmemBytes = 0;
  cfg.stream = at::cuda::getCurrentCUDAStream();
  cudaLaunchAttribute at[1];
  at[0].id = cudaLaunchAttributeClusterDimension;
  at[0].val.clusterDim.x = c > 0 ? c : 1; at[0].val.clusterDim.y = 1; at[0].val.clusterDim.z = 1;
  cfg.attrs = at; cfg.numAttrs = c > 0 ? 1 : 0;
  if (mode == 0) { cudaFuncSetAttribute(empty_k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaLaunchKernelEx(&cfg, empty_k, x.data_ptr<float>()); }
  else { cudaFuncSetAttribute(ld1_k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1); cudaLaunchKernelEx(&cfg, ld1_k, (const int*)a.data_ptr<int>(), x.data_ptr<float>()); }
}
void run(torch::Tensor pt, torch::Tensor kc, torch::Tensor vc, int64_t chunk, int64_t ctas_per_req, int64_t depth, int64_t occ, torch::Tensor sink) {
  const int B = pt.size(0), max_pages = pt.size(1);
  const int rowb = kc.numel() / (kc.size(0));
  dim3 grid(ctas_per_req, B);
  #define L(D) { size_t smem = (D + 1) * 64 * 256 + 2 * (D + 1) * 64 * 4; if (occ == 1 && smem < 120000) smem = 120000; \
    cudaFuncSetAttribute(gbig<D>, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem); \
    gbig<D><<<grid, 128, smem, at::cuda::getCurrentCUDAStream()>>>(pt.data_ptr<int>(), kc.data_ptr<unsigned char>(), vc.data_ptr<unsigned char>(), max_pages, chunk, rowb, sink.data_ptr<float>()); }
  if (depth == 2) L(2) else if (depth == 3) L(3) else if (depth == 4) L(4) else if (depth == 6) L(6) else L(8)
}
"""


def _probe():
    import time, math, statistics
    T0 = time.time()
    dev = torch.device("cuda")

    def prn(*a):
        print(*a, flush=True)

    prn("PROBE", torch.cuda.get_device_name(), torch.version.cuda)
    FP8 = torch.float8_e4m3fn

    def gen(batch, ctx, layer, q_len, spread="fixed", seed=1):
        g = torch.Generator(device=dev).manual_seed(seed)
        longest = ctx if spread == "fixed" else math.ceil(ctx * 1.075)
        if spread == "fixed":
            seq = torch.full((batch,), ctx, dtype=torch.int64, device=dev)
        else:
            u = torch.rand((batch,), generator=g, device=dev)
            seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)
        pages_per = seq + q_len
        max_pages = longest + q_len
        total = batch * max_pages
        perm = torch.randperm(total, generator=g, device=dev).to(torch.int32)
        pt = torch.full((batch, max_pages), -1, dtype=torch.int32, device=dev)
        offs = torch.cumsum(pages_per, 0) - pages_per
        pp, oo = pages_per.tolist(), offs.tolist()
        for b in range(batch):
            pt[b, :pp[b]] = perm[oo[b]:oo[b] + pp[b]]
        kc = torch.randn((total, 1, 2, 64), generator=g, device=dev).to(FP8)
        vc = torch.randn((total, 1, 2, 64), generator=g, device=dev).to(FP8)
        qkv = torch.randn((batch, q_len, 2560), generator=g, device=dev).to(torch.bfloat16)
        positions = (seq[:, None] + torch.arange(q_len, device=dev)).reshape(-1)
        cache_loc = torch.gather(pt.long(), 1, positions.view(batch, q_len)).reshape(-1)
        w = 2048 if layer == "sliding" else 0
        return {
            "qkv": qkv, "positions": positions, "cache_loc": cache_loc,
            "cache_seqlens": (seq + q_len).to(torch.int32),
            "cu_seqlens_q": torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=dev),
            "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
            "k_scale": torch.tensor(1.0, dtype=torch.float32, device=dev),
            "v_scale": torch.tensor(1.0, dtype=torch.float32, device=dev),
            "page_table": pt, "seq_lens": seq.to(torch.int32),
            "config": {"batch": batch, "q_len": q_len, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64,
                       "page_size": 1, "window": w, "rope_theta": 500000.0 if w else 0.0,
                       "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0},
        }

    flush = torch.ones(96 << 20, dtype=torch.float32, device=dev)

    def graph(fn):
        st = torch.cuda.Stream()
        st.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(st):
            fn(); fn()
        torch.cuda.current_stream().wait_stream(st)
        torch.cuda.synchronize()
        gr = torch.cuda.CUDAGraph()
        with torch.cuda.graph(gr):
            fn()
        return gr

    xb = torch.zeros(1, device=dev)
    gbase = graph(lambda: xb.add_(1))

    def timeit(fns, reps=40):
        gs = [graph(f) for f in fns]
        ts = [[] for _ in gs]
        tb = []
        for rep in range(reps):
            for k, gr in enumerate(gs + [gbase]):
                flush.sum()
                a = torch.cuda.Event(enable_timing=True)
                b = torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); b.record()
                torch.cuda.synchronize()
                (ts[k] if k < len(gs) else tb).append(a.elapsed_time(b) * 1e3)
        base = statistics.median(tb)
        return [statistics.median(t) - base for t in ts]

    pbufs = {}

    def launch(data, K, C, flags, chunk=None):
        cfg = data["config"]
        batch, length = cfg["batch"], cfg["q_len"]
        max_pages = data["page_table"].shape[1]
        key = (batch, length, K, C, cfg["rope_theta"])
        if key not in pbufs:
            gpart = torch.empty(max(1, batch * 2 * K * 64 * 68), dtype=torch.float32, device=dev)
            counter = torch.zeros(batch * 2 * 64, dtype=torch.int32, device=dev)
            theta = cfg["rope_theta"] or 1.0
            inv_freq = (1.0 / (theta ** (torch.arange(0, 64, 2, device=dev).float() / 64))).contiguous()
            pbufs[key] = (gpart, counter, inv_freq)
        gpart, counter, inv_freq = pbufs[key]
        if chunk is None:
            chunk = -(-max_pages // (K * C)) if not cfg["window"] else 0
        out = torch.empty((batch, length, 1024), dtype=torch.bfloat16, device=dev)
        _module().run(data["qkv"], data["seq_lens"], data["page_table"], data["cache_loc"], data["k_cache"],
                      data["v_cache"], data["k_scale"], data["v_scale"], inv_freq, gpart, counter, out, batch,
                      length, 16, 2, 0, cfg["window"], 1 if cfg["rope_theta"] else 0, K, C, chunk, flags,
                      cfg["sm_scale"] * cfg["qk_scale_factor"], DBG)
        return out

    def timeline(name, fn, names, reps=5):
        rows = []
        for r in range(reps):
            DBG.zero_(); flush.sum(); torch.cuda.synchronize()
            fn(); torch.cuda.synchronize()
            d = DBG.view(-1, 32).cpu()
            d = d[d[:, 0] > 0]
            rows.append(d)
        dd = rows[-1]
        if (dd[:, 21] > 0).any():
            sel = dd[:, 21] > 0
            cyc = (dd[sel, 21] - dd[sel, 20]).double(); ns = (dd[sel, 10] - dd[sel, 0]).double()
            prn(f"   SM clock {(cyc / ns).median().item():.3f} GHz")
        prn(f"TL {name}: ctas {rows[0].shape[0]}  (us from first CTA start; p0/p10/p50/p90/p100 over CTAs, median of {reps} runs)")
        for i, nm in enumerate(names):
            if not nm:
                continue
            qs = []
            for d in rows:
                t0 = d[:, 0].min()
                v = d[:, i]
                v = v[v > 0]
                if v.numel() == 0:
                    qs.append(None); continue
                v = ((v - t0).double() / 1000.0).sort().values
                n = v.numel()
                qs.append([v[0].item(), v[int(0.1 * (n - 1))].item(), v[int(0.5 * (n - 1))].item(), v[int(0.9 * (n - 1))].item(), v[-1].item(), n])
            qs = [q for q in qs if q is not None]
            if not qs:
                continue
            med = [statistics.median(q[j] for q in qs) for j in range(6)]
            prn(f"  {i:2d} {nm:12s} " + " ".join(f"{x:6.2f}" for x in med[:5]) + f"  n={int(med[5])}")

    L1N = ["start", "qkv_rows", "idx_landed", "prep_done", "tile0", "tile1", "tile_last", "loop_end", "clu_wait",
           "rx_all", "clu_merged", "last_arr", "end"]
    GN = ["start", "qkv_rows", "idx_landed", "prep_done", "c0_tile0", "c1_tile0", "c0_end", "c1_end", "rx_all",
          "clu_merged", "last_arr", "end"]

    def ref_check(name, out, ref):
        err = ((out.float() - ref.float()).norm() / ref.float().norm()).item()
        if err > 1e-2:
            prn(f"  !! {name}: rel diff vs default {err:.3e}")

    # ---------------- launch overhead and the random-gather ceiling
    try:
        gm = load_inline("probe_gbig2", cpp_sources="void run(torch::Tensor pt, torch::Tensor kc, torch::Tensor vc, int64_t chunk, int64_t ctas_per_req, int64_t depth, int64_t occ, torch::Tensor sink);\nvoid run_empty(torch::Tensor x, torch::Tensor a, int64_t g, int64_t t, int64_t c, int64_t mode);",
                         cuda_sources=GBIG_SRC, functions=["run", "run_empty"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
        prn(f"t={time.time() - T0:.1f}s gbig compiled")
        xx = torch.zeros(4, device=dev); aa = torch.zeros(1 << 20, dtype=torch.int32, device=dev)
        lc = [(1, 32, 0, 0), (16, 128, 0, 0), (16, 128, 16, 0), (224, 128, 16, 0), (224, 128, 0, 0), (120, 512, 4, 0), (28, 512, 14, 0), (16, 128, 0, 1), (16, 128, 16, 1)]
        ts = timeit([lambda c=c: gm.run_empty(xx, aa, *c) for c in lc], reps=60)
        prn("LAUNCH (grid, block, cluster, 1-load) over base: " + "  ".join(f"{c} {t:.2f}" for c, t in zip(lc, ts)))
        for batch in (32, 16):
            g = torch.Generator(device=dev).manual_seed(7)
            longest = math.ceil(80000 * 1.075)
            u = torch.rand((batch,), generator=g, device=dev)
            seq = (80000 * (1 + 0.075 * (2 * u - 1))).long().clamp(1, longest)
            mp = longest + 1
            tot = batch * mp
            perm = torch.randperm(tot, generator=g, device=dev).to(torch.int32)
            pt = torch.full((batch, mp), -1, dtype=torch.int32, device=dev)
            pp = (seq + 1).tolist(); off = 0
            for b in range(batch):
                pt[b, :pp[b]] = perm[off:off + pp[b]]; off += pp[b]
            kc = torch.empty((tot, 128), dtype=torch.uint8, device=dev).random_(0, 120)
            vc = torch.empty((tot, 128), dtype=torch.uint8, device=dev).random_(0, 120)
            sink = torch.zeros(4, device=dev)
            nbytes = sum(pp) * 256
            res = []
            for srt in (False, True):
                if srt:
                    ch = -(-mp // 8)
                    for b in range(batch):
                        for c0 in range(0, mp, ch):
                            seg = pt[b, c0:c0 + ch]
                            v = seg[seg >= 0].sort().values
                            seg[:v.numel()] = v
                gc = [(8, 3, 2), (8, 2, 2), (4, 4, 1), (16, 2, 2), (16, 3, 2)] if not srt else [(8, 3, 2), (8, 2, 2), (4, 4, 1)]
                ts = timeit([lambda c=c: gm.run(pt, kc, vc, -(-mp // c[0]), c[0], c[1], c[2], sink) for c in gc], reps=12)
                res += [f"{'S' if srt else ''}{c} {t:.1f}us/{nbytes / t / 1e6:.2f}TB/s" for c, t in zip(gc, ts)]
            prn(f"GATHER B={batch} ({nbytes / 1e6:.0f} MB): " + "  ".join(res))
            del pt, kc, vc
        torch.cuda.empty_cache()
    except Exception as e:
        prn("ERR gbig", repr(e)[:300])
    prn(f"t={time.time() - T0:.1f}s")

    # ---------------- decode 1 full
    try:
        d1f = gen(1, 80000, "full", 1)
        ref = launch(d1f, 14, 16, 0).clone()
        cfgs = [(14, 16, 0), (14, 16, 1024), (14, 16, 512), (8, 16, 0), (12, 16, 0), (15, 8, 0), (16, 8, 0), (16, 8, 512),
                (30, 8, 0), (32, 8, 0), (32, 4, 0), (32, 4, 512), (7, 16, 0), (16, 16, 0)]
        for K, C, f in cfgs:
            ref_check(f"d1f {K},{C},{f}", launch(d1f, K, C, f), ref)
        ts = timeit([lambda K=K, C=C, f=f: launch(d1f, K, C, f) for K, C, f in cfgs])
        prn("SWEEP decode1 full: " + "  ".join(f"({K},{C},{f}) {t:.2f}" for (K, C, f), t in zip(cfgs, ts)))
        timeline("decode1 full (14,16) 4st", lambda: launch(d1f, 14, 16, 0), L1N)
        timeline("decode1 full (16,8) 10st", lambda: launch(d1f, 16, 8, 512), L1N)
        timeline("decode1 full (32,4) 4st", lambda: launch(d1f, 32, 4, 0), L1N)
        del d1f
    except Exception as e:
        prn("ERR d1f", repr(e)[:300])
    prn(f"t={time.time() - T0:.1f}s")

    # ---------------- decode 1 sliding
    try:
        d1s = gen(1, 80000, "sliding", 1)
        ref = launch(d1s, 1, 16, 1).clone()
        cfgs = [(1, 16, 1), (1, 12, 1), (1, 8, 1), (1, 16, 0), (1, 14, 1)]
        for K, C, f in cfgs:
            ref_check(f"d1s {K},{C},{f}", launch(d1s, K, C, f), ref)
        ts = timeit([lambda K=K, C=C, f=f: launch(d1s, K, C, f) for K, C, f in cfgs], reps=60)
        prn("SWEEP decode1 sliding: " + "  ".join(f"({K},{C},{f}) {t:.2f}" for (K, C, f), t in zip(cfgs, ts)))
        timeline("decode1 sliding (1,16)", lambda: launch(d1s, 1, 16, 1), L1N)
        del d1s
    except Exception as e:
        prn("ERR d1s", repr(e)[:300])
    prn(f"t={time.time() - T0:.1f}s")

    # ---------------- verify 1 full
    try:
        v1f = gen(1, 80000, "full", 8)
        ref = launch(v1f, 15, 4, 98).clone()
        cfgs = [(15, 4, 98), (15, 4, 98 | 2048), (32, 2, 98), (16, 2, 98), (7, 8, 98), (15, 8, 0), (7, 16, 0), (14, 8, 0)]
        for K, C, f in cfgs:
            ref_check(f"v1f {K},{C},{f}", launch(v1f, K, C, f), ref)
        ts = timeit([lambda K=K, C=C, f=f: launch(v1f, K, C, f) for K, C, f in cfgs])
        prn("SWEEP verify1 full: " + "  ".join(f"({K},{C},{f}) {t:.2f}" for (K, C, f), t in zip(cfgs, ts)))
        timeline("verify1 full attn8g (15,4)", lambda: launch(v1f, 15, 4, 98), GN)
        timeline("verify1 full attn8g (32,2)", lambda: launch(v1f, 32, 2, 98), GN)
        del v1f
    except Exception as e:
        prn("ERR v1f", repr(e)[:300])
    prn(f"t={time.time() - T0:.1f}s")

    # ---------------- verify 1 sliding
    try:
        v1s = gen(1, 80000, "sliding", 8)
        ref = launch(v1s, 1, 14, 67).clone()
        cfgs = [(1, 14, 67), (1, 16, 67), (1, 12, 67), (1, 8, 67), (1, 14, 66)]
        for K, C, f in cfgs:
            ref_check(f"v1s {K},{C},{f}", launch(v1s, K, C, f), ref)
        ts = timeit([lambda K=K, C=C, f=f: launch(v1s, K, C, f) for K, C, f in cfgs], reps=60)
        prn("SWEEP verify1 sliding: " + "  ".join(f"({K},{C},{f}) {t:.2f}" for (K, C, f), t in zip(cfgs, ts)))
        timeline("verify1 sliding attn8g (1,14)", lambda: launch(v1s, 1, 14, 67), GN)
        del v1s
    except Exception as e:
        prn("ERR v1s", repr(e)[:300])
    prn(f"PROBE done t={time.time() - T0:.1f}s")
    pbufs.clear()
    torch.cuda.empty_cache()


try:
    _probe()
except Exception as _e:
    print("PROBE failed", repr(_e)[:500], flush=True)
