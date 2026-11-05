"""Hang / race stress for the fixed ring (full2 barriers): graph replays at T 9-32 (and 1-8) behind a spin predecessor
(carveout 100) and a DRAM-streaming predecessor, every pcap / NWG; output checked after every batch of replays."""
import os, sys, importlib.util, torch, time
spec = importlib.util.spec_from_file_location("p", "/work/muse_bf16_proj/scratch/oproj/probe_ofkr16c.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
from torch.utils.cpp_extension import load_inline
os.environ["TORCH_CUDA_ARCH_LIST"] = "9.0a"
wg = load_inline("h2p_ofkr_v6", cpp_sources=m._H2P_WG_CPP, cuda_sources=m._H2P_WG_SRC, functions=["cdr_set", "wgemm", "h2p_pred", "ofk", "ofkr"],
                 extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], extra_ldflags=["-lcuda"], verbose=False)
ns = {"torch": torch}; exec(m._H2P_PY, ns)
dev = torch.device("cuda"); g = torch.Generator(device=dev).manual_seed(7)
zb = torch.empty(0, device=dev); N, K = 8192, 1024
W = (torch.randn((N, K), generator=g, device=dev) / 32.0).to(torch.bfloat16)
Wt = ns["_pack_tiles"](W.contiguous())
big = torch.empty(256 << 20, dtype=torch.uint8, device=dev).random_(0, 255)
sink = torch.zeros(16, dtype=torch.int32, device=dev)
t0 = time.time(); total = 0; bad = 0
for T, RR in ((9, 14), (12, 14), (16, 14), (16, 12), (17, 10), (24, 10), (32, 10), (32, 12)):
    x = torch.randn((T, K), generator=g, device=dev).to(torch.bfloat16); xs = x.clone()
    ref = x.float() @ W.float().t()
    for pc in (512 | 2, 512 | 4, 512, 2, 4):
        for PL, MB in ((0.3, 0), (2.0, 0), (1.0, 8)):
            a = torch.zeros((T, N), device=dev)
            def f():
                a.fill_(float("nan")); wg.h2p_pred(xs, x, PL, 100, big, 0, MB << 20, sink); wg.ofkr(Wt, x, a, zb, pc | (RR << 16))
            s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(s):
                f()
            torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
            gr = torch.cuda.CUDAGraph()
            with torch.cuda.graph(gr):
                f()
            for r in range(40):
                gr.replay()
                if r % 5 == 4:
                    torch.cuda.synchronize()
                    e = ((a - ref).norm() / ref.norm()).item()
                    if not (e < 1e-5):
                        bad += 1; print("BAD", T, pc, PL, MB, r, e, flush=True)
                total += 1
            torch.cuda.synchronize()
    print(f"T={T} done, replays {total}, bad {bad}, {time.time() - t0:.0f}s", flush=True)
print("STRESS total", total, "bad", bad, flush=True)
