# probe14 (check only): sk18 (balanced skinny kernel with spill-first cross-CTA sums) vs the v20 kernels and cuBLAS
# at m = 1, 8 on the judge GPU. kernel_fn is plain cuBLAS (correct, unoptimized).
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
s = open(root + 'sub_v20.py').read()
sk18 = open(root + 'src/sk18.cu').read()
s = s.replace('"""Dense projections with losslessly compressed weights (v17).', '"""Probe 14 (check only): sk18 vs v20 kernels at m <= 8; kernel_fn is cuBLAS.\n\nDense projections with losslessly compressed weights (v17).', 1)
i = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
s = s[:i] + sk18 + s[i:]
s = s.replace('''void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);''', '''void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);
void sk18_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws,
              int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router);''')
s = s.replace('functions=["sk15_run", "sk16_run", "mk_run", "rt14_run", "wg_run"]', 'functions=["sk15_run", "sk16_run", "mk_run", "rt14_run", "wg_run", "sk18_run"]')
s = s.replace('load_inline("muse_proj_v20"', 'load_inline("muse_probe14"')
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + r'''def plan_sk18(S, KB, G, rows, cols, hb, lb, part=None):
    """sk18: CTA c owns whole strips [c q, (c+1) q) after its share of the spill units; warp w takes list index w + 16 n."""
    q = S // G
    SU = (S - q * G) * KB
    sbeg = (torch.arange(G + 1, dtype=torch.int64) * SU) // G
    ns = sbeg[1:] - sbeg[:-1]
    kb = cols // 64 if part is None else (cols // 64) * 2 + part
    strip = rows // 16
    main = strip < G * q
    c_main = strip // max(q, 1)
    us = (strip - G * q) * KB + kb
    c_sp = ((us + 1) * G - 1) // max(SU, 1)
    c = torch.where(main, c_main, c_sp)
    cc = c.clamp(max=G - 1)
    i = torch.where(main, ns[cc] + (strip - c_main * q) * KB + kb, us - sbeg[cc])
    return _records(c, i % 16, i // 16, rows, cols, hb, lb, G)


def prepare(weights: Weights):
    import time
    t0 = time.time()
    dev = weights["qkv_gate"].device
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    print("GPU", torch.cuda.get_device_name(dev), "SMs", nsm, flush=True)
    ext = _get_ext()
    print(f"compiled {time.time() - t0:.0f}s", flush=True)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    ws = torch.zeros(512 * 8 * 16, dtype=torch.int64, device=dev)
    V20 = {("qkv_gate", 1): ("sk15", 72, 4), ("qkv_gate", 8): ("sk16", 8, 2, 3, 16), ("pooler", 1): ("sk15", 128, 3),
           ("pooler", 8): ("sk16", 8, 2, 4, 16), ("o", 1): ("sk15", 128, 4), ("o", 8): ("sk15", 128, 4),
           ("unpooler", 1): ("sk15", 64, 3), ("unpooler", 8): ("sk16", 8, 1, 4, 16)}
    GS = {"qkv_gate": (132, 120, 96), "pooler": (132, 128), "o": (132, 128), "unpooler": (132, 128, 96), "router": (132, 128, 96)}
    for name in ["qkv_gate", "o", "pooler", "unpooler", "router"]:
        if name == "router":
            r = weights["router"]; hi = r.to(torch.bfloat16); lo = (r - hi.float()).to(torch.bfloat16)
            ch_, cl_ = compress_bf16(hi), compress_bf16(lo)
            S, KB = ch_["S"], 2 * ch_["KB"]
            units = torch.stack([ch_["units"], cl_["units"]], dim=2).reshape(S, KB, 1536).contiguous()
            base, baseb = ch_["base"], cl_["base"]
            rows = torch.cat([ch_["rows"], cl_["rows"]]).cpu(); cols = torch.cat([ch_["cols"], cl_["cols"]]).cpu()
            hb = torch.cat([ch_["hb"], cl_["hb"]]).cpu(); lb = torch.cat([ch_["lb"], cl_["lb"]]).cpu()
            part = torch.cat([torch.zeros_like(ch_["rows"]), torch.ones_like(cl_["rows"])]).cpu()
            hT, lT = hi.t().contiguous(), lo.t().contiguous()
        else:
            comp = compress_bf16(weights[name])
            units, base, baseb = comp["units"], comp["base"], comp["base"]
            S, KB = comp["S"], comp["KB"]
            rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
            part = None
        for m in (1, 8):
            Sl = 64 if (name == "unpooler" and m <= 8) else S
            keep = rows < Sl * 16
            r_, c_, h_, l_ = rows[keep], cols[keep], hb[keep], lb[keep]
            p_ = part[keep] if part is not None else None
            K = weights[name].shape[1]
            n = Sl * 16
            xin = torch.randn((m, K), device=dev).to(torch.bfloat16)
            odt = torch.float32 if name == "router" else torch.bfloat16
            wfull = weights[name][:n].double()
            ref = xin.double() @ wfull.t()
            tol = 2e-5 if name == "router" else 5e-3
            fns, names = [], []
            for G in GS[name]:
                q = Sl // G
                msi = 3 + q
                if msi > 6 or (name == "router" and msi != 3):
                    continue
                esc = plan_sk18(Sl, KB, G, r_, c_, h_, l_, p_).to(dev)
                for R in ((3, 4) if msi <= 4 else (3,)):
                    o_ = torch.empty((m, n), dtype=odt, device=dev)
                    f = (lambda o_=o_, esc=esc, G=G, R=R, msi=msi: ext.sk18_run(units, xin, o_, esc, ws, KB, Sl, base, baseb, G, R, msi, 1 if name == "router" else 0))
                    bad = 0
                    for rep in range(3):
                        o_.zero_(); f(); torch.cuda.synchronize()
                        err = float((o_.double() - ref).norm() / ref.norm())
                        bad += not (err < tol)
                    fns.append(f); names.append(f"sk18 G{G} R{R}" + ("" if not bad else f"!!{err:.1e}"))
            if name == "router":
                o2 = torch.empty((m, n), dtype=odt, device=dev)
                fns.append(lambda o2=o2: ext.rt14_run(r, xin, o2)); names.append("rt14")
                fns.append(lambda: torch.mm(xin, hT, out_dtype=torch.float32) + torch.mm(xin, lT, out_dtype=torch.float32)); names.append("cublas2")
            else:
                ch = V20[(name, m)]
                o2 = torch.empty((m, n), dtype=odt, device=dev)
                if ch[0] == "sk15":
                    e2 = plan_sk15(Sl, KB, ch[1], r_, c_, h_, l_).to(dev); spc = Sl // ch[1]
                    fns.append(lambda o2=o2, e2=e2, spc=spc, ch=ch: ext.sk15_run(units, xin, o2, e2, KB, spc, base, base, ch[1], ch[2], spc, 0, 0))
                else:
                    e2 = plan_sk16(Sl, KB, ch[2], r_, c_, h_, l_, ch[4]).to(dev)
                    fns.append(lambda o2=o2, e2=e2, ch=ch: ext.sk16_run(units, xin, o2, e2, KB, base, base, ch[1], ch[2], ch[3], 0, ch[4]))
                names.append("v20 " + ch[0])
                wl = weights[name][:n]
                fns.append(lambda wl=wl: torch.mm(xin, wl.t())); names.append("cublas")
            ts = _time([_graph(f) for f in fns] + [gfix], reps=25)
            print(f"m={m} {name:8s} | " + " | ".join(f"{nm} {t * 1e3 - ts[-1] * 1e3:.2f}" for nm, t in zip(names, ts[:-1])), flush=True)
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
open(root + 'probe/probe14.py', 'w').write(s)
print('ok', len(s))
