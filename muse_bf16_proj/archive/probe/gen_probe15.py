# probe15 (check only): what bounds mk at m = 16 / 32 on H200? mk variants with x loads off (abl 1), mma off (abl 2),
# deeper weight rings (R = 4), wide CTAs (SPC = 16); cuBLAS for reference. kernel_fn is plain cuBLAS.
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
s = open(root + 'sub_v20.py').read()
mk_old = open(root + 'src/mk_v20.cu').read()
mk_new = open(root + 'src/mk.cu').read()
assert mk_old in s
s = s.replace(mk_old, mk_new)
s = s.replace('"""Dense projections with losslessly compressed weights (v17).', '"""Probe 15 (check only): mk diagnostics at m = 16 / 32; kernel_fn is cuBLAS.\n\nDense projections with losslessly compressed weights (v17).', 1)
s = s.replace('''void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router);''', '''void mk_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t S, int64_t base,
            int64_t MT, int64_t SPC, int64_t CL, int64_t R, int64_t baseb, int64_t router, int64_t abl);''')
s = s.replace('load_inline("muse_proj_v20"', 'load_inline("muse_probe15"')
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
    CF = {
        ("pooler", 32): [(2, 1, 3), (4, 2, 3), (4, 1, 3), (2, 1, 4), (4, 2, 4), (16, 2, 3)],
        ("pooler", 16): [(2, 1, 3), (4, 2, 3), (4, 1, 4), (16, 2, 3)],
        ("unpooler", 32): [(4, 1, 3), (4, 1, 4), (8, 2, 3), (2, 1, 3)],
        ("unpooler", 16): [(4, 1, 3), (4, 1, 4), (8, 2, 3)],
        ("qkv_gate", 32): [(2, 1, 3), (4, 2, 3), (2, 1, 4)],
        ("qkv_gate", 16): [(2, 1, 3), (4, 2, 3)],
    }
    for name in ["pooler", "unpooler", "qkv_gate"]:
        comp = compress_bf16(weights[name])
        S, KB = comp["S"], comp["KB"]
        rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
        K = weights[name].shape[1]
        plans = {}
        for m in (32, 16):
            n = S * 16
            xin = torch.randn((m, K), device=dev).to(torch.bfloat16)
            ref = xin.double() @ weights[name].double().t()
            fns, names = [], []
            for (spc, cl, R) in CF[(name, m)]:
                if (spc, cl) not in plans:
                    plans[(spc, cl)] = plan_mk(S, KB, spc, cl, rows, cols, hb, lb).to(dev)
                esc = plans[(spc, cl)]
                for abl in ((0, 1, 2) if R == 3 and spc < 16 else (0,)):
                    o_ = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                    f = (lambda o_=o_, esc=esc, spc=spc, cl=cl, R=R, abl=abl: ext.mk_run(comp["units"], xin, o_, esc, KB, S, comp["base"], m, spc, cl, R, comp["base"], 0, abl))
                    tag = f"s{spc}c{cl}R{R}" + ("" if abl == 0 else ("-nox" if abl == 1 else "-nomma"))
                    try:
                        f(); torch.cuda.synchronize()
                    except Exception as e:
                        print(f"  {name} m={m} {tag} failed {str(e)[:60]}", flush=True)
                        continue
                    if abl == 0:
                        err = float((o_.double() - ref).norm() / ref.norm())
                        if not err < 5e-3:
                            tag += f"!!{err:.1e}"
                    fns.append(f); names.append(tag)
            if name == "qkv_gate" and m == 16:
                e16 = plan_sk16(S, KB, 2, rows, cols, hb, lb, 16).to(dev)
                o3 = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
                fns.append(lambda: ext.sk16_run(comp["units"], xin, o3, e16, KB, comp["base"], comp["base"], 16, 2, 3, 0, 16)); names.append("sk16")
            if m == 32 and name in ("pooler", "unpooler"):
                # pure streaming reference: sk15 at m = 1 over the same weight (128 CTAs)
                spc1 = S // 128
                e15 = plan_sk15(S, KB, 128, rows, cols, hb, lb).to(dev)
                x1 = xin[:1].contiguous(); o1 = torch.empty((1, n), dtype=torch.bfloat16, device=dev)
                fns.append(lambda e15=e15, spc1=spc1, x1=x1, o1=o1: ext.sk15_run(comp["units"], x1, o1, e15, KB, spc1, comp["base"], comp["base"], 128, 3, spc1, 0, 0)); names.append("sk15m1")
            wl = weights[name]
            fns.append(lambda wl=wl: torch.mm(xin, wl.t())); names.append("cublas")
            ts = _time([_graph(f) for f in fns] + [gfix], reps=25)
            print(f"m={m} {name:8s} | " + " | ".join(f"{nm} {(t - ts[-1]) * 1e3:.2f}" for nm, t in zip(names, ts[:-1])), flush=True)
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
open(root + 'probe/probe15.py', 'w').write(s)
print('ok', len(s))
