

def _probe39():
    # Timing-METHOD probe (check-only): the same graphs under (A) my A/B method (sync per replay, tiny base interleaved),
    # (AN) the same without the per-replay sync, (JN) the judge's loop (no sync, fixed = tiny-graph median from a 200-rep
    # no-sync burst) with our graph alone, (JE) the judge's loop alternating with a code-evicting stand-in for SGLang.
    # Plus empty kernels with launch variants (cluster dims, dynamic smem, grid) under A and AN. Lines start with P39.
    import time, math, statistics
    import torch.utils.cpp_extension as _ce
    T0 = time.time()
    dev = torch.device("cuda")
    FP8 = torch.float8_e4m3fn

    def prn(*a):
        print(*a, flush=True)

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
        return {"qkv": qkv, "positions": positions, "cache_loc": cache_loc, "cache_seqlens": (seq + q_len).to(torch.int32),
                "cu_seqlens_q": torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=dev),
                "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
                "k_scale": torch.tensor(1.0, dtype=torch.float32, device=dev), "v_scale": torch.tensor(1.0, dtype=torch.float32, device=dev),
                "page_table": pt, "seq_lens": seq.to(torch.int32),
                "config": {"batch": batch, "q_len": q_len, "num_q_heads": 16, "num_kv_heads": 2, "head_dim": 64, "page_size": 1,
                           "window": w, "rope_theta": 500000.0 if w else 0.0, "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0}}

    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)   # the judge's 256 MB read flush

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
        torch.cuda.synchronize()
        return gr

    lines = []
    for i in range(16384):
        lines.append(f"x{i % 4} = fmaf(x{i % 4}, a, {(i * 0.000123 + 0.5):.6f}f);")
    src = ("#include <torch/extension.h>\n"
           "__global__ void evict_k(float* out, float a) {\n float x0 = threadIdx.x, x1 = x0 + 1.f, x2 = x0 + 2.f, x3 = x0 + 3.f;\n"
           + "\n".join(lines) + "\n if (x0 + x1 + x2 + x3 == 1234.5f) out[0] = x0;\n}\n"
           "void evict(torch::Tensor out) { evict_k<<<264, 128>>>(out.data_ptr<float>(), 0.999f); }\n"
           "__global__ void e_k(const int* p, int* out) { extern __shared__ int sm[]; const int v = p[blockIdx.x & 1023];\n"
           "  if (v == 12345) out[0] = v + sm[0]; }\n"
           "void launch_e(torch::Tensor p, torch::Tensor out, int64_t grid, int64_t block, int64_t cl, int64_t smem) {\n"
           "  cudaFuncSetAttribute(e_k, cudaFuncAttributeNonPortableClusterSizeAllowed, 1);\n"
           "  cudaFuncSetAttribute(e_k, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem);\n"
           "  cudaLaunchConfig_t cfg = {}; cfg.gridDim = dim3((unsigned)grid, 1, 1); cfg.blockDim = dim3((unsigned)block, 1, 1);\n"
           "  cfg.dynamicSmemBytes = (size_t)smem; cfg.stream = at::cuda::getCurrentCUDAStream();\n"
           "  cudaLaunchAttribute at_[1]; int na = 0;\n"
           "  if (cl > 0) { at_[0].id = cudaLaunchAttributeClusterDimension; at_[0].val.clusterDim.x = (unsigned)cl;\n"
           "    at_[0].val.clusterDim.y = 1; at_[0].val.clusterDim.z = 1; na = 1; }\n"
           "  cfg.attrs = at_; cfg.numAttrs = na;\n"
           "  cudaLaunchKernelEx(&cfg, e_k, (const int*)p.data_ptr<int>(), out.data_ptr<int>()); }\n")
    src = src.replace("#include <torch/extension.h>\n", "#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n")
    em = _ce.load_inline("p39_ev", cpp_sources="void evict(torch::Tensor out);\nvoid launch_e(torch::Tensor p, torch::Tensor out, int64_t grid, int64_t block, int64_t cl, int64_t smem);",
                         cuda_sources=src, functions=["evict", "launch_e"],
                         extra_cuda_cflags=["-O1", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    evbuf = torch.zeros(4, device=dev)
    ip = torch.zeros(4096, dtype=torch.int32, device=dev)
    iout = torch.zeros(4, dtype=torch.int32, device=dev)
    xb = torch.zeros(1, device=dev)
    gt = graph(lambda: xb.add_(1))
    gev = graph(lambda: em.evict(evbuf))
    prn(f"P39 {torch.cuda.get_device_name()} compiled t={time.time() - T0:.1f}s")

    def evs():
        return torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)

    def run_sync(gs, reps):
        ts = [[] for _ in gs]
        for r in range(reps):
            order = list(range(len(gs))) if r % 2 == 0 else list(reversed(range(len(gs))))
            for k in order:
                flush.sum()
                a, b = evs()
                a.record(); gs[k].replay(); b.record()
                torch.cuda.synchronize()
                ts[k].append(a.elapsed_time(b) * 1e3)
        return [statistics.median(t) for t in ts]

    def run_nosync(gs, reps):
        es = [[] for _ in gs]
        for r in range(reps):
            order = list(range(len(gs))) if r % 2 == 0 else list(reversed(range(len(gs))))
            for k in order:
                flush.sum()
                a, b = evs()
                a.record(); gs[k].replay(); b.record()
                es[k].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median([a.elapsed_time(b) * 1e3 for a, b in e]) for e in es]

    for it in range(2):
        fixed = run_nosync([gt], 200)[0]
        ts_, tn_ = run_sync([gt], 60)[0], run_nosync([gt], 60)[0]
        prn(f"P39 tiny: fixed(judge-style, 200 no-sync) {fixed:6.2f} | sync {ts_:6.2f} | no-sync {tn_:6.2f}")
    shapes = [(1, "sliding", 1, "fixed", "d1s"), (1, "sliding", 8, "fixed", "v1s"), (16, "sliding", 1, "agentic", "d16s"),
              (1, "full", 1, "fixed", "d1f"), (1, "full", 8, "fixed", "v1f"), (16, "sliding", 8, "agentic", "v16s")]
    for (B, layer, L, spread, nm) in shapes:
        try:
            d = gen(B, 80000, layer, L, spread)
            g = graph(lambda: kernel_fn(d))
            res = []
            for it in range(2):
                A = run_sync([g, gt], 40)
                AN = run_nosync([g, gt], 40)
                fixed = run_nosync([gt], 200)[0]
                JN = run_nosync([g], 40)[0]
                JE = run_nosync([g, gev], 40)
                AE = run_sync([g, gev, gt], 40)
                res.append(f"A {A[0] - A[1]:6.2f} | AN {AN[0] - AN[1]:6.2f} | JN {JN - fixed:6.2f} | JE {JE[0] - fixed:6.2f} | AE {AE[0] - AE[2]:6.2f}"
                           f"  (abs: A {A[0]:6.2f}/{A[1]:5.2f} AN {AN[0]:6.2f}/{AN[1]:5.2f} fixed {fixed:5.2f} JE-ev {JE[1]:6.2f})")
            for r_ in res:
                prn(f"P39 {nm:5s} {r_}")
            del d, g
            torch.cuda.empty_cache()
        except Exception as e:
            prn("P39 ERR", nm, repr(e)[:300])
    cfgs = [(32, 256, 0, 0), (32, 256, 16, 0), (32, 256, 16, 100 * 1024), (224, 256, 16, 100 * 1024), (132, 640, 0, 200 * 1024),
            (128, 640, 2, 200 * 1024), (1, 32, 0, 0)]
    try:
        ge = [graph(lambda c=c: em.launch_e(ip, iout, c[0], c[1], c[2], c[3])) for c in cfgs]
        for it in range(2):
            A = run_sync(ge + [gt], 40)
            AN = run_nosync(ge + [gt], 40)
            prn("P39 empty (grid, block, cluster, smem KB) minus tiny, A | AN: " + "  ".join(
                f"{c[0]}x{c[1]} c{c[2]} s{c[3] // 1024}: {A[k] - A[-1]:5.2f} | {AN[k] - AN[-1]:5.2f}" for k, c in enumerate(cfgs)))
    except Exception as e:
        prn("P39 ERR empty", repr(e)[:300])
    prn(f"P39 done t={time.time() - T0:.1f}s")


try:
    _probe39()
except Exception as _e:
    print("P39 failed", repr(_e)[:500], flush=True)
