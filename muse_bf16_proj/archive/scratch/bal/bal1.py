# qkv balance premise test: the same bytes on 144 CTAs (2304 x 8192, 12 SMs hold two CTAs) vs 128 CTAs (2048 x 9216,
# one CTA per SM, 9 units per warp) with the v87 qkv m=1 rd pick (VE) and its escape-free diagnostic (bit 27).
# usage (container, under the GPU lock): python scratch/bal/bal1.py
import os, sys, math, statistics, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
CODES = [8388725, 8388725 | (1 << 27), 8389349, 8389349 | (1 << 27)]
xl = " ".join(f"RDX(1, 1, 16, 1, {k}, {c})" for c in CODES for k in (8, 9))
ext = load_inline("bal1", cpp_sources="void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);",
                  cuda_sources=f"#define RD_XLIST {xl}\n" + open('/work/muse_bf16_proj/src/rd.cu').read(), functions=["rd_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_NO_LEGACY", "-DD9_LAYOUT", "-DRD_ER4", "-DRD_ESR=16"], verbose=False)
dev = 'cuda'
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=151):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device=dev); gfix = graph(lambda: z.add_(1))
W = ref.generate_weights(ref.WEIGHTS_SEED)
g = torch.Generator(device=dev).manual_seed(11)
mats = {"qkv 2304x8192 (144 CTAs)": W["qkv_gate"],
        "syn 2048x9216 (128 CTAs)": (torch.randn((2048, 9216), generator=g, device=dev) / math.sqrt(9216)).to(torch.bfloat16),
        "syn 2048x8192 (128 CTAs, -11% bytes)": (torch.randn((2048, 8192), generator=g, device=dev) / math.sqrt(8192)).to(torch.bfloat16)}
gs, names, keep = [], [], []
for name, w in mats.items():
    comp = sub.compress_bf16(w.contiguous())
    S, KB = comp["S"], comp["KB"]
    WK, CS = 16, 1
    KU = KB // WK
    units = comp["units"].view(S, 1, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous().to(dev)
    esc = sub.plan_rd_ve(S, KB, WK, CS, comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()).to(dev)
    for m in (1, 8):
        x = ref.generate_input(m, "qkv_gate", seed=5)["x"]
        if w.shape[1] != x.shape[1]:
            x = torch.randn((m, w.shape[1]), generator=g, device=dev).to(torch.bfloat16)
        refo = (x.double() @ w.double().t())
        for code in (CODES[:2] if m == 1 else CODES[2:]):
            out = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device=dev)
            fn = (lambda u=units, x=x, out=out, e=esc, KB=KB, b=comp["base"], c=code: ext.rd_run(u, x, out, e, KB, b, 1, 1, 16, 1, 1, c))
            fn(); torch.cuda.synchronize()
            err = float((out.double() - refo).norm() / refo.norm())
            keep.append((units, x, out, esc))
            gs.append(graph(fn)); names.append(f"{name} m={m} code {code}{' (escape-free diag)' if code >> 27 & 1 else ''} err {err:.1e}")
t = tg([gfix] + gs)
for n_, v in zip(names, t[1:]):
    print(f"{v - t[0]:7.2f} us  {n_}", flush=True)
