"""Upper bound of L2 staging: d1/v1/d16/d32 layer replay time when chosen weight tensors are L2-resident (evict_last
real loads) at replay start, vs cold. Outside the timed graph: flush (256 MB read) -> warm -> replay -> discard.
python warm_ub.py layer.py shapes(d1s,v1s,...) cases(none,o,o+p30,...)  [REPS env]"""
import os, sys, math, statistics, importlib.util, fcntl
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline

CU = r"""
#include <torch/extension.h>
#include <cuda_runtime.h>
#include <ATen/cuda/CUDAContext.h>
__global__ void warm_k(const char* p, long long n) {
  long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 32;
  long long st = (long long)gridDim.x * blockDim.x * 32;
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  for (; i < n; i += st) {
    unsigned v; asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(p + i), "l"(pol));
    if (v == 0x12345679u) asm volatile("trap;");
  }
}
__global__ void disc_k(const char* p, long long n) {
  long long i = ((long long)blockIdx.x * blockDim.x + threadIdx.x) * 128;
  long long st = (long long)gridDim.x * blockDim.x * 128;
  for (; i + 128 <= n; i += st) asm volatile("discard.global.L2 [%0], 128;" :: "l"(p + i) : "memory");
}
__global__ void warm_sm(const char* p, int G, int U, int a, int k, long long ust, int disc) {
  // stage-major: units [u0(b) + a, u0(b) + a + k) of every pooler CTA b (u0(b) = U * b / G), one load per 32 B sector
  const int b = blockIdx.x;
  const int u0 = (int)((long long)U * b / G), u1 = (int)((long long)U * (b + 1) / G);
  uint64_t pol; asm volatile("createpolicy.fractional.L2::evict_last.b64 %0, 1.0;" : "=l"(pol));
  for (int u = u0 + a; u < u0 + a + k && u < u1; u++) {
    const char* q = p + (long long)u * ust;
    if (disc) { for (int i = threadIdx.x * 128; i + 128 <= ust; i += blockDim.x * 128) asm volatile("discard.global.L2 [%0], 128;" :: "l"(q + i) : "memory"); continue; }
    for (int i = threadIdx.x * 32; i < ust; i += blockDim.x * 32) {
      unsigned v; asm volatile("ld.global.L1::no_allocate.L2::cache_hint.u32 %0, [%1], %2;" : "=r"(v) : "l"(q + i), "l"(pol));
      if (v == 0x12345679u) asm volatile("trap;");
    }
  }
}
void warmsm(torch::Tensor t, int64_t G, int64_t U, int64_t a, int64_t k, int64_t ust, int64_t disc) {
  warm_sm<<<(int)G, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)t.data_ptr(), (int)G, (int)U, (int)a, (int)k, ust, (int)disc);
}
void warm(torch::Tensor t, int64_t off, int64_t n) {
  warm_k<<<264, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)t.data_ptr() + off, n);
}
void disc(torch::Tensor t, int64_t off, int64_t n) {
  disc_k<<<264, 256, 0, at::cuda::getCurrentCUDAStream()>>>((const char*)t.data_ptr() + off, n & ~127LL);
}
"""
CPP = "#include <torch/extension.h>\nvoid warm(torch::Tensor t, int64_t off, int64_t n);\nvoid disc(torch::Tensor t, int64_t off, int64_t n);\nvoid warmsm(torch::Tensor t, int64_t G, int64_t U, int64_t a, int64_t k, int64_t ust, int64_t disc);\n"
W = load_inline("l2ub_warm2", cpp_sources=CPP, cuda_sources=CU, functions=["warm", "disc", "warmsm"],
                extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)

LAY = sys.argv[1]
shapes = sys.argv[2].split(",")
cases = sys.argv[3].split(",")
REPS = int(os.environ.get("REPS", "24"))
dev = "cuda"
w = ref.generate_weights(ref.WEIGHTS_SEED, device=dev, router_seed=7566792160692502263)
spec = importlib.util.spec_from_file_location("ublay", LAY)
L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
st = L.prepare(w)


def tens(name):
    v = st[name]
    return v[0] if isinstance(v, (tuple, list)) else v


def nb(t):
    return t.numel() * t.element_size()


TARGETS = {"o": ("o_t", 0, None), "p30": ("pr_c", 0, 30 << 20), "p20": ("pr_c", 0, 20 << 20), "p": ("pr_c", 0, None),
           "q": ("uk_q8_units", 0, None)}
flush = torch.ones(256 << 20 >> 2, dtype=torch.float32, device=dev)
gen = torch.Generator(device=dev).manual_seed(4321)
_gb = torch.Generator().manual_seed(5354)
mean = torch.randn((8192,), generator=_gb).to(dev)
shared = torch.randn((4, 8192), generator=_gb).to(dev)
cfgs = {"d1s": (1, 1, "sliding"), "d1f": (1, 1, "full"), "v1s": (1, 8, "sliding"), "v1f": (1, 8, "full"),
        "d16s": (16, 1, "sliding"), "d32s": (32, 1, "sliding")}
for sh in shapes:
    Bt, Lq, layer = cfgs[sh]
    T, ctx = Bt * Lq, 80000
    window = 2048 if layer == "sliding" else 0
    if Bt > 1:
        u = torch.rand((Bt,), generator=gen, device=dev)
        seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, math.ceil(ctx * 1.075))
        longest = math.ceil(ctx * 1.075)
    else:
        seq = torch.full((Bt,), ctx, dtype=torch.int64, device=dev); longest = ctx
    max_pages = longest + Lq
    total = Bt * max_pages
    perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
    page_table = torch.full((Bt, max_pages), -1, dtype=torch.int32, device=dev)
    pp = (seq + Lq).tolist(); o = 0
    for b in range(Bt):
        page_table[b, :pp[b]] = perm[o:o + pp[b]]; o += pp[b]
    positions = (seq[:, None] + torch.arange(Lq, device=dev)).reshape(-1)
    cache_loc = torch.gather(page_table.long(), 1, positions.view(Bt, Lq)).reshape(-1)
    kc = torch.randn((total, 1, 2, 64), generator=gen, device=dev).to(torch.float8_e4m3fn)
    vc = torch.randn((total, 1, 2, 64), generator=gen, device=dev).to(torch.float8_e4m3fn)
    coef = torch.randn((T, 4), generator=gen, device=dev)
    scl = torch.ones((Bt, Lq, 1), device=dev)
    if 1 < Lq <= 8:
        scl[:, 1:] = 0.6
    scl = scl.reshape(T, 1)
    stream = (scl * (0.7 * mean + math.sqrt(0.9 / 4) * coef @ shared)
              + (1 - 0.9 * scl * scl).sqrt() * torch.randn((T, 8192), generator=gen, device=dev))
    attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
    data = {"stream": stream, "attn_input": attn_input, "positions": positions, "cache_loc": cache_loc,
            "cache_seqlens": (seq + Lq).to(torch.int32), "cu_seqlens_q": torch.arange(0, T + 1, Lq, dtype=torch.int32, device=dev),
            "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
            "k_scale": torch.tensor(1.0, device=dev), "v_scale": torch.tensor(1.0, device=dev),
            "page_table": page_table, "seq_lens": seq.to(torch.int32),
            "local_start": torch.tensor([0], dtype=torch.int32, device=dev),
            "config": {"batch": Bt, "q_len": Lq, "tokens": T, "hidden": 8192, "num_q_heads": 16, "num_kv_heads": 2,
                       "head_dim": 64, "page_size": 1, "window": window, "rope_theta": 500000.0 if window else 0.0,
                       "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0, "n_experts": 256,
                       "top_k": 8, "local_experts": 32}}
    ids = L.kernel_fn(data, st)[2]; torch.cuda.synchronize()
    data["local_start"].fill_(32 * int(torch.bincount((ids.long() // 32).flatten(), minlength=8).argmax().item()))
    s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s_):
        for _ in range(2):
            L.kernel_fn(data, st)
    torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        L.kernel_fn(data, st)
    torch.cuda.synchronize()
    res = {c: [] for c in cases}
    for r in range(REPS):
        for c in cases:
            parts = [] if c == "none" else c.split("+")
            flush.sum(); torch.cuda.synchronize()
            for pt in parts:
                if pt.startswith("s"):
                    a_, k_ = (int(x) for x in pt[1:].split("_"))
                    W.warmsm(tens("pr_c"), 132, 4608, a_, k_, 13312, 0); continue
                name, off, n = TARGETS[pt]
                t = tens(name); n = min(n or nb(t), nb(t))
                W.warm(t, off, n)
            torch.cuda.synchronize()
            a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a_.record(); g.replay(); b_.record(); torch.cuda.synchronize()
            res[c].append(a_.elapsed_time(b_) * 1e3)
            for pt in parts:
                if pt.startswith("s"):
                    a_, k_ = (int(x) for x in pt[1:].split("_"))
                    W.warmsm(tens("pr_c"), 132, 4608, a_, k_, 13312, 1); continue
                name, off, n = TARGETS[pt]
                t = tens(name); n = min(n or nb(t), nb(t))
                W.disc(t, off, n)
            torch.cuda.synchronize()
    base = statistics.median(res[cases[0]])
    print(f"UB {sh}: " + " | ".join(f"{c} {statistics.median(v):.1f} ({statistics.median(v) - base:+.1f})" for c, v in res.items()), flush=True)

    del g, kc, vc, data
    torch.cuda.empty_cache()
print("sizes MB: " + ", ".join(f"{k} {nb(tens(v[0])) / 2**20:.1f}" for k, v in TARGETS.items() if v[0] in st), flush=True)
