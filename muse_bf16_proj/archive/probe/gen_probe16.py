# probe16 (check only): per-CTA timelines of mk at m = 16 / 32 on H200 (cluster K split vs none), to see where the
# time above pure streaming goes. kernel_fn is plain cuBLAS.
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
s = open(root + 'sub_v20.py').read()
mk_old = open(root + 'src/mk_v20.cu').read()
mk_new = open(root + 'src/mk.cu').read()
assert mk_old in s
s = s.replace(mk_old, mk_new)
s = s.replace('"""Dense projections with losslessly compressed weights (v17).', '"""Probe 16 (check only): mk timelines at m = 16 / 32; kernel_fn is cuBLAS.\n\nDense projections with losslessly compressed weights (v17).', 1)
s = s.replace('''void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router);''', '''void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router, int64_t abl, torch::Tensor dbg);''')
s = s.replace('load_inline("muse_proj_v20"', 'load_inline("muse_probe16"')
s = s.replace('extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)', 'extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DMK_MORE"], verbose=False)')
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + r'''def prepare(weights: Weights):
    import time
    t0 = time.time()
    dev = weights["qkv_gate"].device
    print("GPU", torch.cuda.get_device_name(dev), flush=True)
    ext = _get_ext()
    print(f"compiled {time.time() - t0:.0f}s", flush=True)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    nodbg = torch.zeros(0, dtype=torch.int64, device=dev)
    dbg = torch.zeros(512 * 8, dtype=torch.int64, device=dev)
    FLB = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    CF = [(nm, mm, tuple(int(v) for v in c.split(':')), int(a)) for nm, mm, c, a in
          [(e.split('/')[0], int(e.split('/')[1]), e.split('/')[2], e.split('/')[3]) for e in os.environ.get("P16CF", "unpooler/32/4:1:3/0,unpooler/32/4:1:3/4").split(',')]]
    comps = {}
    for name, m, (spc, cl, R), ab in CF:
        if name not in comps:
            comps[name] = compress_bf16(weights[name])
        comp = comps[name]
        S, KB = comp["S"], comp["KB"]
        rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
        K = weights[name].shape[1]
        esc = plan_mk(S, KB, spc, cl, rows, cols, hb, lb).to(dev)
        xin = torch.randn((m, K), device=dev).to(torch.bfloat16)
        o_ = torch.empty((m, S * 16), dtype=torch.bfloat16, device=dev)
        G = S // spc * cl
        un = comp["units"] if not ab else comp["units"].view(S // spc, spc, KB, 1536).permute(0, 2, 1, 3).contiguous()
        ref = xin.double() @ weights[name].double().t()
        ext.mk_run(un, xin, o_, esc, KB, S, comp["base"], m, spc, cl, R, comp["base"], 0, ab, nodbg); torch.cuda.synchronize()
        err = float((o_.double() - ref).norm() / ref.norm())
        f = lambda: ext.mk_run(un, xin, o_, esc, KB, S, comp["base"], m, spc, cl, R, comp["base"], 0, ab, nodbg)
        ts = _time([_graph(f), gfix], reps=25)
        runs = []
        for rep in range(9):
            FLB.sum(); torch.cuda.synchronize()
            ext.mk_run(un, xin, o_, esc, KB, S, comp["base"], m, spc, cl, R, comp["base"], 0, ab, dbg)
            torch.cuda.synchronize()
            d = dbg.view(-1, 8)[:G, :6].cpu().double()
            d = (d - d[:, 0].min()) / 1e3
            runs.append(d)
        d = torch.stack(runs).median(dim=0).values
        ck = dbg.view(-1, 8)[:G, 6].cpu().double()
        line = f"m={m} {name:8s} s{spc}c{cl}R{R}{'g' if ab else ' '} G={G} err={err:.0e} t={(ts[0] - ts[1]) * 1e3:.2f} |"
        for k, nm in enumerate(["start", "unit0", "loopend", "red", "cluster", "end"]):
            col = d[:, k]
            if nm == "cluster" and cl == 1:
                continue
            line += f" {nm} {float(col.min()):.2f}/{float(col.median()):.2f}/{float(col.max()):.2f}"
        print(line + f" | thread0 epilogue clocks median {float(ck.median()):.0f} max {float(ck.max()):.0f}", flush=True)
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
open(root + 'probe/probe16.py', 'w').write(s)
print('ok', len(s))
