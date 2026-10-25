# probe18 (check only): per-CTA timelines (start, first data, loop end, reduced, end) of the m <= 8 kernels on H200:
# where does the time above pure streaming go? Also a pure-streaming reference (sk15 at m=1). kernel_fn is cuBLAS.
import subprocess
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
subprocess.run(['python3', root + 'src/mk.py', 'src/sub24_tmpl.py', 'probe/_p18base.py'], check=True, cwd=root)
s = open(root + 'probe/_p18base.py').read()
s = s.replace('"""Dense projections with losslessly compressed weights (v24).', '"""Probe 18 (check only): timelines of the m <= 8 kernels; kernel_fn is cuBLAS.\n\nDense projections (v24 base).', 1)
s = s.replace('load_inline("muse_proj_v24"', 'load_inline("muse_probe18"')
s = s.replace('extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DMK_MORE"]', 'extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DMK_MORE", "-DSK_TL"]')
i = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
j = s.index('"""', i)
s = s[:j] + r'''
torch::Tensor sk_tl(int64_t which) {
  auto t = torch::empty({2048 * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  if (which == 15) cudaMemcpyFromSymbol(t.data_ptr(), sk15::tl, sizeof(sk15::tl), 0, cudaMemcpyDeviceToDevice);
  else if (which == 16) cudaMemcpyFromSymbol(t.data_ptr(), sk16::tl, sizeof(sk16::tl), 0, cudaMemcpyDeviceToDevice);
  else cudaMemcpyFromSymbol(t.data_ptr(), sk18::tl, sizeof(sk18::tl), 0, cudaMemcpyDeviceToDevice);
  return t;
}
''' + s[j:]
s = s.replace('void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);', 'void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);\ntorch::Tensor sk_tl(int64_t which);')
s = s.replace('functions=["sk15_run", "sk16_run", "mk_run", "rt14_run", "wg_run", "sk18_run", "rt2_run"]', 'functions=["sk15_run", "sk16_run", "mk_run", "rt14_run", "wg_run", "sk18_run", "rt2_run", "sk_tl"]')
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + r'''def prepare(weights: Weights):
    import time, statistics
    t0 = time.time()
    dev = weights["qkv_gate"].device
    print("GPU", torch.cuda.get_device_name(dev), flush=True)
    ext = _get_ext()
    print(f"compiled {time.time() - t0:.0f}s", flush=True)
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    ws64 = torch.zeros(512 * 8 * 16, dtype=torch.int64, device=dev)
    FLB = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    comps = {}
    CF = [("pooler", 1, ("sk15", 128, 3)), ("pooler", 8, ("sk16", 8, 2, 3, 16)), ("qkv_gate", 1, ("sk18", 3)), ("qkv_gate", 8, ("sk16", 8, 2, 4, 16)),
          ("o", 1, ("sk15", 128, 3)), ("o", 8, ("sk15", 128, 3)), ("unpooler", 1, ("sk16", 8, 1, 4, 16)), ("unpooler", 8, ("sk16", 8, 1, 4, 16)),
          ("unpooler", 1, ("sk15", 64, 3))]
    for name, m, ch in CF:
        if name not in comps:
            comps[name] = compress_bf16(weights[name])
        comp = comps[name]
        S, KB = comp["S"], comp["KB"]
        Sl = 64 if name == "unpooler" else S
        rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
        keep = rows < Sl * 16
        r_, c_, h_, l_ = rows[keep], cols[keep], hb[keep], lb[keep]
        K = weights[name].shape[1]
        x = torch.randn((m, K), device=dev).to(torch.bfloat16)
        o_ = torch.empty((m, Sl * 16), dtype=torch.bfloat16, device=dev)
        if ch[0] == "sk15":
            esc = plan_sk15(Sl, KB, ch[1], r_, c_, h_, l_).to(dev); spc = Sl // ch[1]; G = ch[1]; which = 15
            f = lambda: ext.sk15_run(comp["units"], x, o_, esc, KB, spc, comp["base"], comp["base"], ch[1], ch[2], spc, 0, 0)
        elif ch[0] == "sk16":
            esc = plan_sk16(Sl, KB, ch[2], r_, c_, h_, l_, ch[4]).to(dev); G = Sl // ch[2]; which = 16
            f = lambda: ext.sk16_run(comp["units"], x, o_, esc, KB, comp["base"], comp["base"], ch[1], ch[2], ch[3], 0, ch[4])
        else:
            esc = plan_sk18(Sl, KB, nsm, r_, c_, h_, l_).to(dev); G = nsm; which = 18
            f = lambda: ext.sk18_run(comp["units"], x, o_, esc, ws64, KB, Sl, comp["base"], comp["base"], nsm, ch[1], 3 + Sl // nsm, 0)
        ts = _time([_graph(f), gfix], reps=25)
        runs = []
        for rep in range(9):
            FLB.sum(); torch.cuda.synchronize()
            f(); torch.cuda.synchronize()
            d = ext.sk_tl(which).view(-1, 8)[:G, :5].cpu().double()
            d = (d - d[:, 0].min()) / 1e3
            runs.append(d)
        d = torch.stack(runs).median(dim=0).values
        line = f"{name:8s} m={m} {ch} G={G} t={(ts[0] - ts[1]) * 1e3:.2f} |"
        for k, nm in enumerate(["start", "first", "loopend", "reduced", "end"]):
            line += f" {nm} {float(d[:, k].min()):.2f}/{float(d[:, k].median()):.2f}/{float(d[:, k].max()):.2f}"
        print(line, flush=True)
    print(f"probe done {time.time() - t0:.0f}s", flush=True)
    st = {name: w.contiguous() for name, w in weights.items()}
    r = weights["router"]; hi = r.to(torch.bfloat16); lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous(); st["router_lo_t"] = lo.t().contiguous()
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
'''
s = s.replace('# okc: problem=muse_bf16_proj\n', '# okc: problem=muse_bf16_proj\n', 1)
open(root + 'probe/probe18.py', 'w').write(s)
print('ok', len(s))
