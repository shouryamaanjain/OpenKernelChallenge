#!/usr/bin/env python3
"""Standalone harness for the layer's unpooler wq (T 9..32) from a layer submission file (read-only extraction).

Builds the layer's UK module unchanged (renamed), packs W with the layer's own uk packers, checks vs fp32 and times
CUDA-graph replays (optional 4 us PDL predecessor that writes x) in regimes:
  full  : N=8192 K=4096 (unpooler), 128 row groups
  pc44  : N=2816 K=4096, 44 row groups (same bytes per CTA; per-CTA-bound proxy)
"""
import argparse, os, sys, time
import torch
from torch.utils.cpp_extension import load_inline

ap = argparse.ArgumentParser()
ap.add_argument("--base", default="/home/ubuntu/okc-work/muse_decode_layer/sub_final55.py")
ap.add_argument("--tag", default="wq")
ap.add_argument("--T", default="16,32")
ap.add_argument("--regimes", default="full,pc44")
ap.add_argument("--pred", type=float, default=4.0)
ap.add_argument("--reps", type=int, default=200)
ap.add_argument("--rounds", type=int, default=5)
ap.add_argument("--cfg", default="")  # override "nt,ws[,xs]" (else the layer's: m<=32 -> 32,16,8)
args = ap.parse_args()
TXT = open(args.base).read()


def grab(name, raw=True):
    key = name + (' = r"""' if raw else ' = """')
    a = TXT.index(key) + len(key)
    return TXT[a:TXT.index('"""', a)]


uk_src = grab("UK_SRC")
_extra = os.environ.get("WQ_EXTRA", "")
if _extra:
    a_ = "#define WQ_LIST(X) X(32, 1, 1, 16, 8, 1, 4) X(128, 1, 1, 12, 8, 1, 4) X(32, 1, 3, 16, 16, 1, 4)"
    assert uk_src.count(a_) == 1
    uk_src = uk_src.replace(a_, a_ + " " + _extra)
uk_cpp = grab("UK_CPP", raw=False)
uk_src += r"""
__global__ void wqh_pred_kernel(const uint4* __restrict__ src, uint4* __restrict__ dst, int n16, long long spin) {
asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
long long t0 = clock64();
if (threadIdx.x == 0) { while (clock64() - t0 < spin) {} }
__syncthreads();
for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < n16; i += gridDim.x * blockDim.x) dst[i] = src[i];
}
void wqh_pred(torch::Tensor src, torch::Tensor dst, double spin_us) {
int n16 = (int)(dst.numel() * dst.element_size() / 16);
wqh_pred_kernel<<<132, 128, 0, at::cuda::getCurrentCUDAStream()>>>((const uint4*)src.data_ptr(), (uint4*)dst.data_ptr(), n16, (long long)(spin_us * 1830.0));
}
"""
uk_cpp += "void wqh_pred(torch::Tensor src, torch::Tensor dst, double spin_us);\n"
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
t0 = time.time()
uk = load_inline("wqh_" + args.tag, cpp_sources=uk_cpp, cuda_sources=uk_src,
                 functions=["rd_run", "wq_run", "wqx_run", "uk_set_carve", "px_set_pdl", "wqh_pred"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
print(f"[{args.tag}] compiled in {time.time() - t0:.0f} s", flush=True)
a0 = TXT.index("def _uk__d9(units):")
ns = {"torch": torch, "os": os}
exec(TXT[a0:TXT.index("def _uk_prepare_qkv(", a0)], ns)

dev = torch.device("cuda")
torch.manual_seed(77)
REG = {"full": (8192, 3), "pc44": (2816, 3), "pc22": (1408, 6)}
for reg in args.regimes.split(","):
    N, ncopy = REG[reg]
    K = 4096
    packs, Ws = [], []
    for c in range(ncopy):
        W = (torch.randn(N, K, device=dev) * 0.02).to(torch.bfloat16)
        comp = ns["_uk_compress_bf16"](W)
        cn = ns["_uk_compress_nat"](W)
        S, KB = comp["S"], comp["KB"]
        units = ns["_uk_wq_stream"](ns["_uk_wg_units"](cn["units"], 1), KB, 1)
        esc = ns["_uk_plan_wq"](S, KB, 1, 1, comp["rows"], comp["cols"], comp["hb"], 4).to(dev)
        packs.append((units, esc, KB, comp["base"]))
        Ws.append(W)
    for T in [int(t) for t in args.T.split(",")]:
        nt, ws, xs = (32, 16, 8) if T <= 32 else (128, 12, 8)
        if args.cfg:
            cv = [int(v) for v in args.cfg.split(",")]
            nt, ws = cv[0], cv[1]
            xs = cv[2] if len(cv) > 2 else 8
        x = torch.randn(T, K, device=dev).to(torch.bfloat16)
        xsrc = x.clone()
        out = torch.empty(T, N, device=dev, dtype=torch.bfloat16)
        dbg = torch.zeros(0, dtype=torch.int64, device=dev)

        def call(c):
            if args.pred > 0:
                uk.wqh_pred(xsrc, x, args.pred)
            un, esc, KB, base = packs[c]
            uk.wq_run(un, x, out, esc, KB, base, nt, 1, 1, ws, xs, dbg, (1 << 16) | (4 << 20) | (1 << 24))
        for c in range(ncopy):
            call(c)
            torch.cuda.synchronize()
            ref = x.float() @ Ws[c].float().t()
            e = ((out.float() - ref).norm() / ref.norm()).item()
            assert e < 1e-2, (reg, T, c, e)
        g, gz = torch.cuda.CUDAGraph(), torch.cuda.CUDAGraph()
        s = torch.cuda.Stream()
        s.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(s):
            for c in range(ncopy):
                call(c)
        torch.cuda.current_stream().wait_stream(s)
        torch.cuda.synchronize()
        NPG = 12
        with torch.cuda.graph(g):
            for r in range(NPG):
                call(r % ncopy)
        with torch.cuda.graph(gz):
            for r in range(NPG):
                if args.pred > 0:
                    uk.wqh_pred(xsrc, x, args.pred)
        ts, tz = [], []
        for rnd in range(args.rounds):
            for gg, acc in ((g, ts), (gz, tz)):
                gg.replay(); torch.cuda.synchronize()
                e_s, e_e = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e_s.record()
                for _ in range(args.reps // NPG + 1):
                    gg.replay()
                e_e.record(); torch.cuda.synchronize()
                acc.append(e_s.elapsed_time(e_e) * 1000 / ((args.reps // NPG + 1) * NPG))
        ts.sort(); tz.sort()
        t = ts[len(ts) // 2] - tz[len(tz) // 2]
        mb = N * K * 1.5 / 1e6
        grid = N // 64
        print(f"[{args.tag}] {reg:5s} T={T} N={N} nt={nt} ws={ws} xs={xs} grid~{grid} err {e:.1e}: {t:7.2f} us  {mb / t:5.2f} TB/s  "
              f"{mb * 1e6 / t / grid / 1e3:5.1f} GB/s/CTA  spread {ts[-1] - ts[0]:.2f}", flush=True)
