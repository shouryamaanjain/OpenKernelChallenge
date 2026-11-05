"""Make an H200 probe lab: a copy of a hybrid submission (with an embedded D1K block) whose prepare() also measures,
judge-style (cold-L2 read before every graph replay, the empty-graph fixed cost subtracted):
  1. launch cost of empty kernels in our CTA shapes (1 x 32 / 132 x 352 / 132 x 544 threads, 0 / 205 / 220 KB smem),
  2. a cold routing read inside a launch (132 CTAs read 8 ids, write 4 B),
  3. a grid counter barrier (relaxed atomicAdd, then ld.cg polls; per-CTA arrive / seen stamps),
  4. a store -> poll chain (CTA 0 stores a flag 4 us after its first read; 131 CTAs poll it; per-CTA seen stamps)
     with a plain / atomic / st.release.gpu store and 0 / 32 ns poll backoff,
  5. D1K bound variants, paired against D1K itself (TIMING ONLY: D1_NOMMA skips the decode + MMA, D1_NOWAITC skips
     the combine's wait), split by local expert count.
Diagnostics only: kernel_fn is the base's. usage: python tools/mkprobe.py base.py out.py [--d1var tag=-DX,-DY ...]"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("out")
ap.add_argument("--d1var", action="append", default=[])
ap.add_argument("--reps", type=int, default=160)
ap.add_argument("--nomicro", action="store_true", help="skip the launch / chain / barrier micro-probes (D1K variants only)")
ap.add_argument("--egprof", action="store_true", help="also a traced D1K run (D1_TRACE + D1_WEND + D1_EGPROF): end-game chain per call")
ap.add_argument("--egvar", action="append", default=[], help="tag=-DX,-DY: another traced end-game run with these extra flags")
a = ap.parse_args()

full = open(a.base).read()
d1vars = [(v.split("=", 1)[0], [f for f in v.split("=", 1)[1].split(",") if f]) for v in a.d1var]

probe = r'''

# ===================================================================================================================
# H200 probe lab (diagnostics in prepare only; tools/mkprobe.py)
# ===================================================================================================================
_PROBE_CU = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__device__ __forceinline__ unsigned long long pgt() {
  unsigned long long t; asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(t)); return t;
}
__global__ void pk_empty(int* p) { extern __shared__ int sm[]; if (threadIdx.x == 0 && p[0] == 12345) sm[0] = 1; }
__global__ void pk_ids(const int* ids, int* out) {
  __shared__ int sm[8];  // (static: the dynamic carve-out may be 0 bytes)
  if (threadIdx.x < 8) sm[threadIdx.x] = __ldg(ids + threadIdx.x);
  __syncthreads();
  if (threadIdx.x == 0) out[blockIdx.x * 32] = sm[0] + sm[7];
}
// grid counter barrier: relaxed add, then ld.cg polls until the call's target (the counter only grows)
__global__ void pk_bar(int* ctr, unsigned long long* st, int ns) {
  if (threadIdx.x == 0) {
    const int G = gridDim.x;
    const unsigned long long t0 = pgt();
    const int old = atomicAdd(ctr, 1);
    const int target = (old / G + 1) * G;
    int v;
    do { if (ns) __nanosleep(ns); v = __ldcg(ctr); } while (v < target && pgt() - t0 < 200000ull);
    st[blockIdx.x * 4 + 0] = t0; st[blockIdx.x * 4 + 1] = pgt();
  }
}
// store -> poll chain: every CTA reads the flag (cold), CTA 0 stores old + 1 four us later, the others poll for it
__global__ void pk_chain(int* flag, unsigned long long* st, int ns, int mode) {
  if (threadIdx.x == 0) {
    const int old = __ldcg(flag);
    const unsigned long long ts = pgt();
    if (blockIdx.x == 0) {
      while (pgt() - ts < 4000ull) { }
      const unsigned long long t0 = pgt();
      if (mode == 0) *(volatile int*)flag = old + 1;
      else if (mode == 1) atomicExch(flag, old + 1);
      else asm volatile("st.release.gpu.global.s32 [%0], %1;" :: "l"(flag), "r"(old + 1) : "memory");
      st[0] = t0; st[1] = pgt();
    } else {
      int v;
      do { if (ns) __nanosleep(ns); v = __ldcg(flag); } while (v == old && pgt() - ts < 200000ull);
      st[blockIdx.x * 4 + 0] = ts; st[blockIdx.x * 4 + 1] = pgt(); st[blockIdx.x * 4 + 2] = (unsigned long long)(v - old);
    }
  }
}
static void set_smem(const void* f, int smem) { cudaFuncSetAttribute(f, cudaFuncAttributeMaxDynamicSharedMemorySize, smem); }
void p_empty(torch::Tensor p, int64_t grid, int64_t threads, int64_t smem) {
  set_smem((const void*)pk_empty, (int)smem);
  pk_empty<<<(int)grid, (int)threads, (size_t)smem, at::cuda::getCurrentCUDAStream()>>>((int*)p.data_ptr());
}
void p_ids(torch::Tensor ids, torch::Tensor out, int64_t grid, int64_t threads, int64_t smem) {
  set_smem((const void*)pk_ids, (int)smem);
  pk_ids<<<(int)grid, (int)threads, (size_t)smem, at::cuda::getCurrentCUDAStream()>>>((const int*)ids.data_ptr(), (int*)out.data_ptr());
}
void p_bar(torch::Tensor ctr, torch::Tensor st, int64_t grid, int64_t threads, int64_t smem, int64_t ns) {
  set_smem((const void*)pk_bar, (int)smem);
  pk_bar<<<(int)grid, (int)threads, (size_t)smem, at::cuda::getCurrentCUDAStream()>>>((int*)ctr.data_ptr(), (unsigned long long*)st.data_ptr(), (int)ns);
}
void p_chain(torch::Tensor flag, torch::Tensor st, int64_t grid, int64_t threads, int64_t smem, int64_t ns, int64_t mode) {
  set_smem((const void*)pk_chain, (int)smem);
  pk_chain<<<(int)grid, (int)threads, (size_t)smem, at::cuda::getCurrentCUDAStream()>>>((int*)flag.data_ptr(), (unsigned long long*)st.data_ptr(), (int)ns, (int)mode);
}
"""
_PROBE_CPP = """
void p_empty(torch::Tensor p, int64_t grid, int64_t threads, int64_t smem);
void p_ids(torch::Tensor ids, torch::Tensor out, int64_t grid, int64_t threads, int64_t smem);
void p_bar(torch::Tensor ctr, torch::Tensor st, int64_t grid, int64_t threads, int64_t smem, int64_t ns);
void p_chain(torch::Tensor flag, torch::Tensor st, int64_t grid, int64_t threads, int64_t smem, int64_t ns, int64_t mode);
"""
_PROBE_D1VARS = __D1VARS__
_PROBE_REPS = __REPS__
_PROBE_MICRO = __MICRO__
_PROBE_EG = __EGPROF__
_PROBE_EGVARS = __EGVARS__


def _pr_inputs(bs, seed, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((bs, 4096), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((bs, 256), generator=gen, device=device)
    z = torch.randn((256,), generator=gen, device=device)
    u = torch.rand((256,), generator=gen, device=device).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(8, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),
            "config": {"local_start": 0, "local_count": 32}}


def _probe_lab(state):
    import statistics, time
    dev = state["own"]["w1"].device
    m = load_inline("probe170_c", cpp_sources=_PROBE_CPP, cuda_sources=_PROBE_CU,
                    functions=["p_empty", "p_ids", "p_bar", "p_chain"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    flush = torch.ones(64 << 22, dtype=torch.float32, device=dev)
    lines = []

    def graph(fn):
        fn(); torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            fn()
        return g

    def timeit(g, reps):
        ts = []
        for _ in range(reps):
            flush.sum()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); g.replay(); e1.record()
            torch.cuda.synchronize()
            ts.append(e0.elapsed_time(e1) * 1e3)
        return statistics.median(ts), sorted(ts)[len(ts) // 10]

    xz = torch.zeros(1, device=dev)
    ge = graph(lambda: xz.add_(1))
    fc, _ = timeit(ge, 100)
    lines.append(f"probe fixed cost (x.add_ graph) {fc:.2f} us")
    if not _PROBE_MICRO:
        cfgs = []
    p = torch.zeros(64, dtype=torch.int32, device=dev)
    cfgs = [(1, 32, 0), (132, 352, 0), (132, 352, 205 * 1024), (132, 544, 0), (132, 544, 220 * 1024), (132, 512, 227 * 1024)]
    for c in cfgs:
        g = graph(lambda c=c: m.p_empty(p, c[0], c[1], c[2]))
        med, p10 = timeit(g, 80)
        lines.append(f"probe empty grid {c[0]:3d} x {c[1]:3d} thr smem {c[2] // 1024:3d} KB: {med - fc:+6.2f} us over fixed (p10 {p10 - fc:+6.2f})")
    ids = torch.randint(0, 256, (8,), dtype=torch.int32, device=dev)
    micro = _PROBE_MICRO
    ob = torch.zeros(132 * 32, dtype=torch.int32, device=dev)
    for smem in ((0, 205 * 1024) if micro else ()):
        g = graph(lambda smem=smem: m.p_ids(ids, ob, 132, 352, smem))
        med, p10 = timeit(g, 80)
        lines.append(f"probe ids-read grid 132 x 352 smem {smem // 1024:3d} KB: {med - fc:+6.2f} us over fixed (p10 {p10 - fc:+6.2f})")
    st = torch.zeros(132 * 4, dtype=torch.int64, device=dev)
    ctr = torch.zeros(64, dtype=torch.int32, device=dev)
    for ns in ((0, 32) if micro else ()):
        g = graph(lambda ns=ns: m.p_bar(ctr, st, 132, 352, 205 * 1024, ns))
        med, _ = timeit(g, 60)
        # one stamped replay after a flush
        sp = []
        for _ in range(9):
            flush.sum(); g.replay(); torch.cuda.synchronize()
            s = st.view(132, 4).cpu()
            arr, seen = s[:, 0], s[:, 1]
            sp.append(((seen.min() - arr.max()).item() / 1e3, (seen.max() - arr.max()).item() / 1e3,
                       (arr.max() - arr.min()).item() / 1e3))
        sp.sort()
        lines.append(f"probe barrier ns {ns:2d}: graph {med - fc:+6.2f} us over fixed | last arrive -> first seen "
                     f"{sp[4][0]:.2f} us, -> last seen {sp[4][1]:.2f} us | arrival spread {sp[4][2]:.2f} us (median of 9)")
    flag = torch.zeros(64, dtype=torch.int32, device=dev)
    for mode in ((0, 1, 2) if micro else ()):
        for ns in (0, 32):
            g = graph(lambda mode=mode, ns=ns: m.p_chain(flag, st, 132, 352, 205 * 1024, ns, mode))
            med, _ = timeit(g, 40)
            rs = []
            for _ in range(9):
                flush.sum(); g.replay(); torch.cuda.synchronize()
                s = st.view(132, 4).cpu()
                t0 = s[0, 0].item()
                ok = int((s[1:, 2] > 0).sum())
                d = (s[1:, 1] - t0).double() / 1e3  # (int64 difference first: globaltimer ns do not fit a float)
                rs.append((d.min().item(), d.median().item(), d.max().item(), ok, (s[0, 1] - s[0, 0]).item() / 1e3))
            rs.sort(key=lambda r: r[1])
            r = rs[4]
            lines.append(f"probe chain store {['plain', 'atomic', 'release'][mode]:7s} ns {ns:2d}: graph {med - fc:+6.2f} us | "
                         f"store -> seen min {r[0]:.2f} med {r[1]:.2f} max {r[2]:.2f} us (seen {r[3]}/131; store instr {r[4]:.2f} us)")
    for ln in lines:
        print(ln, flush=True)
    # D1K bound variants, paired against D1K itself
    own = state["own"]
    tags = ["d1k"] + [t for t, _ in _PROBE_D1VARS]
    flagsets = [list(_D1K_FLAGS)] + [list(_D1K_FLAGS) + f for _, f in _PROBE_D1VARS]
    mods = {t: _d1k_module(f) for t, f in zip(tags, flagsets)}
    sts = {t: _d1k_state(dev) for t in tags}
    owns = {t: own for t in tags}
    if any("-DD1_CSC" in f for f in flagsets):  # D1_CSC variants read the A path's compressed unit copies
        owc = dict(own)
        okc = True
        for key in ("w1", "w2"):
            packed = []
            for e in range(own[key].shape[0]):
                c, o = _csc_pack(own[key][e])
                packed.append(c)
                okc = okc and o
            owc[key] = torch.stack(packed).contiguous()
        print(f"probe d1k csc copies fit {okc}", flush=True)
        for t, f in zip(tags, flagsets):
            if "-DD1_CSC" in f:
                owns[t] = owc
    d0 = _pr_inputs(1, 1)
    sx, sid, stw = d0["hidden_states"].clone(), d0["topk_ids"].clone(), d0["topk_weights"].clone()
    sdata = {"hidden_states": sx, "topk_ids": sid, "topk_weights": stw, "config": d0["config"]}
    graphs, outs = {}, {}
    for t in tags:
        outs[t] = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
        _d1k_run(mods[t], sdata, owns[t], sts[t], outs[t])
        torch.cuda.synchronize()
        graphs[t] = graph(lambda t=t: _d1k_run(mods[t], sdata, owns[t], sts[t], outs[t]))
    res = {t: {} for t in tags}
    t_start = time.time()
    i = 0
    for i in range(_PROBE_REPS):
        if time.time() - t_start > 55:
            break
        d = _pr_inputs(1, 60000 + i)
        sx.copy_(d["hidden_states"]); sid.copy_(d["topk_ids"]); stw.copy_(d["topk_weights"])
        E = int(((d["topk_ids"] >= 0) & (d["topk_ids"] < 32)).sum())
        order = tags[i % len(tags):] + tags[:i % len(tags)]
        for t in order:
            flush.sum()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); graphs[t].replay(); e1.record()
            torch.cuda.synchronize()
            res[t].setdefault(E, []).append(e0.elapsed_time(e1) * 1e3 - fc)
    out = [f"probe d1k variants: reps {i + 1}"]
    for E in sorted(res["d1k"]):
        b = res["d1k"][E]
        parts = [f"d1k {statistics.median(b):6.2f}"]
        for t in tags[1:]:
            v = res[t][E]
            pr = [b[j] / v[j] for j in range(len(v))]
            parts.append(f"{t} {statistics.median(v):6.2f} (x{statistics.median(pr):.3f})")
        out.append(f"probe E={E} n {len(b):3d}: " + " | ".join(parts))
    if _PROBE_EG:
        # end game of traced calls (D1_TRACE + D1_WEND + D1_EGPROF), us from the earliest CTA entry: consumers' last post
        # (median / max over CTAs), R = the last reduction epilogue (max over CTAs), the combine pollers' loop exit
        # (inputs complete) relative to R, combine end, poll iterations; medians over calls
      for egtag, egfl in [("base", [])] + list(_PROBE_EGVARS):
        try:
            tm = _d1k_module(list(_D1K_FLAGS) + ["-DD1_TRACE", "-DD1_WEND", "-DD1_EGPROF"] + list(egfl))
            tst = _d1k_state(dev)
            tout = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
            _d1k_run(tm, sdata, own, tst, tout)
            torch.cuda.synchronize()
            tg = graph(lambda: _d1k_run(tm, sdata, own, tst, tout))
            for want in (2, 3):
                rec = {k: [] for k in ("dmed", "dmax", "R", "p0", "x_min", "x_med", "x_max", "c_x_med", "c_x_max", "cmax", "nmed", "nmax")}
                seed, got = 91000, 0
                while got < 24 and seed < 93000:
                    d = _pr_inputs(1, seed)
                    seed += 1
                    if int(((d["topk_ids"] >= 0) & (d["topk_ids"] < 32)).sum()) != want:
                        continue
                    got += 1
                    sx.copy_(d["hidden_states"]); sid.copy_(d["topk_ids"]); stw.copy_(d["topk_weights"])
                    tst["trace"].zero_()
                    flush.sum()
                    tg.replay()
                    torch.cuda.synchronize()
                    t = tst["trace"].view(-1, 32).cpu().double()
                    t0 = t[:, 0].min()
                    us = lambda v: float(v - t0) / 1000.0
                    done = t[:, 16:24].max(dim=1).values
                    R = t[:, 25].max()
                    nc = min(128, t.shape[0])
                    p0, p1, nn, ce = t[:nc, 28], t[:nc, 29], t[:nc, 30], t[:nc, 7]
                    lag = (p1 - R) / 1000.0
                    rec["dmed"].append(us(done.median())); rec["dmax"].append(us(done.max())); rec["R"].append(us(R))
                    rec["p0"].append(us(p0.median()))
                    rec["x_min"].append(float(lag.min())); rec["x_med"].append(float(lag.median())); rec["x_max"].append(float(lag.max()))
                    rec["c_x_med"].append(float(((ce - p1) / 1000.0).median())); rec["c_x_max"].append(float(((ce - p1) / 1000.0).max()))
                    rec["cmax"].append(us(ce.max())); rec["nmed"].append(float(nn.median())); rec["nmax"].append(float(nn.max()))
                md = {k: statistics.median(v) for k, v in rec.items() if v}
                if md:
                    out.append(f"probe eg {egtag} E={want} n {got}: done med {md['dmed']:.2f} max {md['dmax']:.2f} | R (last epilogue) "
                               f"{md['R']:.2f} | poll start med {md['p0']:.2f} | poll exit - R min {md['x_min']:.2f} med "
                               f"{md['x_med']:.2f} max {md['x_max']:.2f} | comb end - exit med {md['c_x_med']:.2f} max "
                               f"{md['c_x_max']:.2f} | comb end max {md['cmax']:.2f} | polls med {md['nmed']:.0f} max {md['nmax']:.0f}")
        except Exception as ex:  # diagnostics only
            out.append(f"probe eg {egtag} failed: " + repr(ex)[:300])
    for ln in out:
        print(ln, flush=True)
    return lines + out
'''.replace("__D1VARS__", repr(d1vars)).replace("__REPS__", str(a.reps)).replace("__MICRO__", str(not a.nomicro)).replace("__EGPROF__", str(a.egprof)).replace("__EGVARS__", repr([(v.split("=", 1)[0], [f for f in v.split("=", 1)[1].split(",") if f]) for v in a.egvar]))

old = '''    st["d1k"] = _d1k_state(own["w1"].device)
    torch.cuda.synchronize()
    return st
'''
assert full.count(old) == 1, "prepare tail not found"
new = '''    st["d1k"] = _d1k_state(own["w1"].device)
    try:
        st["probe"] = _probe_lab(st)
    except Exception as ex:  # diagnostics only
        print("probe failed:", repr(ex)[:600], flush=True)
    torch.cuda.synchronize()
    return st
'''
full = full.replace(old, new)
k = full.index("def prepare(weights):\n    # the external MAIN build compiles")
full = full[:k] + probe.lstrip("\n") + "\n\n" + full[k:]
compile(full, a.out, "exec")
open(a.out, "w").write(full)
print("wrote", a.out, "d1 variants", d1vars)
