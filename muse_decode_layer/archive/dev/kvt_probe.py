"""KV L2-toucher experiment (H100): wraps a layer's kernel_fn so a tiny kernel first loads every sliding-window K / V
sector (one 4-byte evict_last load per 32 B) of the past positions, then prints the per-kernel timeline (cold L2 graph
replays) with and without it. usage: python dev/kvt_probe.py layer.py IDX[,IDX] [mode]  (mode 1 = toucher, 0 = none)"""
import sys, os, json, statistics, tempfile
import torch
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, "/work/harness"); sys.path.insert(0, "/work/muse_decode_layer")
from run import Impl, gen, load_module, capture, flush_l2, gpu_lock  # noqa
SRC = r"""
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <stdint.h>
__global__ void kvt_kernel(const int* __restrict__ pt, int ldpt, const int* __restrict__ sl, const uint8_t* __restrict__ kc,
                           const uint8_t* __restrict__ vc, int B, int W, int nper) {
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  const int tid = blockIdx.x * blockDim.x + threadIdx.x, nt = gridDim.x * blockDim.x;
  uint32_t acc = 0;
  for (int i = tid; i < B * W * 8; i += nt) {
    const int s = i >> 3, part = i & 7, b = s / W, j = s % W;
    const int L = sl[b], pos = L - W + j;
    if (pos < 0) continue;
    const int slot = pt[(size_t)b * ldpt + pos];
    const uint8_t* base = (part < 4 ? kc : vc) + (size_t)slot * 128 + (part & 3) * 32;
    uint32_t v; asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(base), "l"(pol));
    acc ^= v;
  }
  if (acc == 0x12345678u && tid == 0) asm volatile("trap;");
}
__global__ void touch_kernel(const uint8_t* __restrict__ base, long n) {
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  uint32_t acc = 0;
  for (long i = (long)(blockIdx.x * blockDim.x + threadIdx.x) * 32; i < n; i += (long)gridDim.x * blockDim.x * 32) {
    uint32_t v; asm volatile("ld.global.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(base + i), "l"(pol)); acc ^= v;
  }
  if (acc == 0x12345678u && threadIdx.x == 0 && blockIdx.x == 0) asm volatile("trap;");
}
void touch(torch::Tensor t) {
  touch_kernel<<<132, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const uint8_t*)t.data_ptr(), (long)(t.numel() * t.element_size()));
}
void kvt(torch::Tensor pt, torch::Tensor sl, torch::Tensor kc, torch::Tensor vc, int64_t W) {
  const int B = sl.size(0);
  kvt_kernel<<<132, 256, 0, at::cuda::getCurrentCUDAStream()>>>(pt.data_ptr<int>(), (int)pt.size(1), sl.data_ptr<int>(),
      (const uint8_t*)kc.data_ptr(), (const uint8_t*)vc.data_ptr(), B, (int)W, 0);
}
"""
mod = load_inline("kvt_probe_mod2", cpp_sources="void kvt(torch::Tensor pt, torch::Tensor sl, torch::Tensor kc, torch::Tensor vc, int64_t W); void touch(torch::Tensor t);",
                  cuda_sources=SRC, functions=["kvt", "touch"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
pdir = "/work/muse_decode_layer"
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
RS = int(os.environ.get("MUSE_RS", "7566792160692502263"))
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda", router_seed=RS)
impl = Impl(os.path.abspath(sys.argv[1]), "x", weights)
idxs = [int(i) for i in sys.argv[2].split(",")]
reps = 12
for ci in idxs:
    case = cases[ci]
    data = gen(ref, case, weights, seed=case.get("seed", 1))
    for mode in (0, 1, 0, 1):
        orig = impl.mod.kernel_fn
        TM = int(os.environ.get("TOUCH_MODE", "0"))
        def run(d, st, _o=orig, _m=mode):
            if _m and TM == 0 and d["config"]["window"]:
                mod.kvt(d["page_table"], d["seq_lens"], d["k_cache"], d["v_cache"], d["config"]["window"])
            if _m and TM == 1:   # small state: ws buffers + every st tensor under 2 MB
                for k, v in st.items():
                    if torch.is_tensor(v) and v.is_cuda and v.numel() * v.element_size() <= (2 << 20) and v.numel() > 0:
                        mod.touch(v)
                for k in ("ws_acc", "ws0"):
                    if k in st: mod.touch(st[k])
            return _o(d, st)
        impl.mod.kernel_fn = run
        g, _ = capture(impl, data)
        impl.mod.kernel_fn = orig
        with gpu_lock():
            for _ in range(3):
                flush_l2(); g.replay()
            torch.cuda.synchronize()
            with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CUDA]) as prof:
                for _ in range(reps):
                    flush_l2(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
        fn = tempfile.mktemp(suffix=".json"); prof.export_chrome_trace(fn)
        ev = [e for e in json.load(open(fn))["traceEvents"] if e.get("cat") == "kernel"]; os.remove(fn)
        ev.sort(key=lambda e: e["ts"])
        groups, cur = [], []
        for e in ev:
            if "reduce_kernel" in e["name"] or "flush" in e["name"].lower():
                if cur: groups.append(cur)
                cur = []; continue
            if "touch_kernel" in e["name"] or "kvt_kernel" in e["name"]:
                continue
            cur.append(e)
        if cur: groups.append(cur)
        n = max(set(len(gq) for gq in groups), key=[len(gq) for gq in groups].count)
        gs = [gq for gq in groups if len(gq) == n]
        parts, prev = [], 0.0
        for i in range(n):
            st0 = statistics.median(gq[i]["ts"] - gq[0]["ts"] for gq in gs)
            en = statistics.median(gq[i]["ts"] + gq[i]["dur"] - gq[0]["ts"] for gq in gs)
            nm = gs[0][i]["name"].replace("void ", "").replace("(anonymous namespace)::", "").split("(")[0].split("<")[0][:12]
            parts.append(f"{nm} {st0:.1f}/{en:.1f} (+{en - prev:.1f})"); prev = max(prev, en)
        print(f"case {ci} {case['load']} {case['layer']} kvt={mode} span {prev:.1f} | " + " | ".join(parts), flush=True)
