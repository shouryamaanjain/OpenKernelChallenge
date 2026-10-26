import sys, os, torch, statistics, fcntl
from torch.utils.cpp_extension import load_inline
sys.path.insert(0, "/work/harness")
from run import flush_l2
src = open("/work/muse_decode_layer/dev/bnd5/bnd5_src_c.cu").read()
ext = load_inline("bnd5t2", cpp_sources="void bnd5(torch::Tensor b, torch::Tensor gb, int64_t use_gb, torch::Tensor s, torch::Tensor alpha, torch::Tensor beta, torch::Tensor gnext, torch::Tensor s_out, torch::Tensor h_out, double eps_b, double eps_s, torch::Tensor zb, int64_t disc); torch::Tensor stamps();",
                  cuda_sources=src, functions=["bnd5", "stamps"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-Xptxas", "-v"], verbose=False)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
dev = "cuda"
for T in (64, 256):
    a = torch.randn(T, 8192, device=dev); s = torch.randn(T, 8192, device=dev)
    al = torch.rand(8192, device=dev); be = torch.rand(8192, device=dev); g = torch.rand(8192, device=dev) + 0.5
    s1 = torch.empty(T, 8192, device=dev); h = torch.empty(T, 8192, device=dev, dtype=torch.bfloat16); z = torch.zeros(0, device=dev)
    rows = []
    for r in range(7):
        flush_l2(); torch.cuda.synchronize()
        if os.environ.get('WARMB'): a.add_(0); torch.cuda.synchronize()
        ext.bnd5(a, a, 0, s, al, be, g, s1, h, 1e-8, 1e-5, z, 0); torch.cuda.synchronize()
        G = (T + (T + 131) // 132 - 1) // ((T + 131) // 132)
        t = ext.stamps().view(512, 8)[:G, :5].double()
        t0 = t[:, 0].min()
        rows.append([((t[:, k] - t0) / 1e3).median().item() for k in range(5)] + [((t[:, 4] - t0) / 1e3).max().item()])
    med = [statistics.median(r[k] for r in rows) for k in range(6)]
    print(f"T={T}: median CTA us: entry {med[0]:.2f} init+issue {med[1]:.2f} data+moments {med[2]:.2f} reduced {med[3]:.2f} stored {med[4]:.2f} | last CTA end {med[5]:.2f}")
