"""Shared-memory carveout probe for a v277-style hybrid file (inside prepare, untimed): does the D1K replay pay for an SM
L1 / shared-memory reconfiguration after the judge-style flush (a torch reduction with little shared memory)?
Three interleaved conditions, each: flush.sum(); [optional pre-kernel]; start event; D1K graph replay; end event:
  A: nothing between the flush and the replay (as the judge),
  B: a dummy kernel requesting ~227 KB of dynamic shared memory (pre-configures the max carveout),
  C: a dummy kernel with no shared memory (controls for "any kernel in between").
If B is faster than A and C by ~us, the D1K launch pays a carveout switch inside the timed region. kernel_fn unchanged.
usage: python tools/mkcarve.py base.py out.py [--reps N]"""
import argparse

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("out")
ap.add_argument("--reps", type=int, default=300)
a = ap.parse_args()
full = open(a.base).read()
old = '''    st = {"own": own, "ext": _X_prepare(weights)}
    _d1k_module()
    st["d1k"] = _d1k_state(own["w1"].device)
    torch.cuda.synchronize()
    return st
'''
assert full.count(old) == 1, "prepare pattern not found"
new = '''    st = {"own": own, "ext": _X_prepare(weights)}
    _d1k_module()
    st["d1k"] = _d1k_state(own["w1"].device)
    torch.cuda.synchronize()
    try:
        _carve(st)
    except Exception as ex:  # diagnostics only
        print("carve failed:", repr(ex)[:400], flush=True)
    torch.cuda.synchronize()
    return st
'''
full = full.replace(old, new)
lab = r'''

# ======================================== carveout probe (inside prepare, untimed) ========================================
_CARVE_REPS = @REPS@
_CARVE_CU = r"""
#include <torch/extension.h>
__global__ void carve_big(int* sink) {
  extern __shared__ int sm[];
  if (threadIdx.x == 0 && sink[0] == 12345) sm[0] = 1;
}
__global__ void carve_small(int* sink) {
  if (threadIdx.x == 0 && sink[0] == 12345) sink[1] = 1;
}
void launch_big(torch::Tensor sink, int64_t grid) {
  const int smem = 227 * 1024;
  cudaFuncSetAttribute(carve_big, cudaFuncAttributeMaxDynamicSharedMemorySize, smem);
  carve_big<<<grid, 32, smem>>>(sink.data_ptr<int>());
}
void launch_small(torch::Tensor sink, int64_t grid) {
  carve_small<<<grid, 32, 0>>>(sink.data_ptr<int>());
}
"""


def _carve_inputs(seed, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((1, 4096), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((1, 256), generator=gen, device=device)
    z = torch.randn((256,), generator=gen, device=device)
    u = torch.rand((256,), generator=gen, device=device).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(8, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32).contiguous(),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float().contiguous(),
            "config": {"local_start": 0, "local_count": 32}}


def _carve(state):
    import statistics, time
    cm = load_inline("carve_probe", cpp_sources="void launch_big(torch::Tensor sink, int64_t grid);\nvoid launch_small(torch::Tensor sink, int64_t grid);",
                     cuda_sources=_CARVE_CU, functions=["launch_big", "launch_small"],
                     extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
    own = state["own"]
    dev = own["w1"].device
    G = own["grid"]
    sink = torch.zeros(4, dtype=torch.int32, device=dev)
    mod = _d1k_module()
    st = _d1k_state(dev)
    d0 = _carve_inputs(1, dev)
    sx, sid, stw = d0["hidden_states"].clone(), d0["topk_ids"].clone(), d0["topk_weights"].clone()
    sdata = {"hidden_states": sx, "topk_ids": sid, "topk_weights": stw, "config": d0["config"]}
    out = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
    _d1k_run(mod, sdata, own, st, out)
    torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        _d1k_run(mod, sdata, own, st, out)
    flush = torch.ones(64 << 22, dtype=torch.float32, device=dev)
    res = {"A": [], "B": [], "C": []}
    t0 = time.time()
    for i in range(_CARVE_REPS):
        if time.time() - t0 > 120:
            break
        d = _carve_inputs(90000 + i, dev)
        sx.copy_(d["hidden_states"]); sid.copy_(d["topk_ids"]); stw.copy_(d["topk_weights"])
        order = ["A", "B", "C"][i % 3:] + ["A", "B", "C"][:i % 3]
        for c in order:
            flush.sum()
            if c == "B":
                cm.launch_big(sink, G)
            elif c == "C":
                cm.launch_small(sink, G)
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); g.replay(); e1.record()
            torch.cuda.synchronize()
            res[c].append(e0.elapsed_time(e1) * 1e3)
    for c in "ABC":
        print(f"carve {c}: median {statistics.median(res[c]):.2f} us (n {len(res[c])})", flush=True)
    n = len(res["A"])
    print(f"carve paired: A/B {statistics.median([res['A'][j] / res['B'][j] for j in range(n)]):.4f} | "
          f"A/C {statistics.median([res['A'][j] / res['C'][j] for j in range(n)]):.4f}", flush=True)
'''.replace("@REPS@", str(a.reps))
k = full.index("\ndef prepare(weights):")
full = full[:k] + lab + "\n" + full[k:]
open(a.out, "w").write(full)
compile(full, a.out, "exec")
print("wrote", a.out)
