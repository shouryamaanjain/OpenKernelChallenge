root = '/home/ubuntu/okc-work/muse_bf16_proj/'
wg4src = open(root + 'src/wg4.cu').read()
wgsrc = open(root + 'src/wg.cu').read()
wgpy = open(root + 'src/wgpy.py').read()
body = r'''
def prepare(weights: Weights):
    t0 = time.time()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    dev = weights["qkv_gate"].device
    print("GPU", torch.cuda.get_device_name(dev), flush=True)
    e4 = load_inline("probe13_wg4", cpp_sources="void wg4_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t NT, int64_t NWG, int64_t router, int64_t abl, torch::Tensor dbg, int64_t SQa, int64_t dbuf);",
                     cuda_sources=WG4_SRC, functions=["wg4_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    e1 = load_inline("probe13_wg", cpp_sources="void wg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, torch::Tensor cnt, int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t NT, int64_t NWG, int64_t router, int64_t abl, torch::Tensor dbg, int64_t SQa);",
                     cuda_sources=WG_SRC, functions=["wg_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    print(f"compiled {time.time() - t0:.0f}s", flush=True)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    ws = torch.zeros(16 << 20, dtype=torch.float32, device=dev)
    cntall = torch.zeros(64 * 4096, dtype=torch.int32, device=dev)
    nodbg = torch.zeros(0, dtype=torch.int64, device=dev)
    cfgs = {"pooler": [(4, 8, 0), (2, 4, 1)], "unpooler": [(4, 4, 0), (2, 2, 1)], "qkv_gate": [(4, 14, 0), (2, 7, 1)], "o": [(4, 4, 0), (1, 1, 1), (2, 2, 1)]}
    ci = 0
    for name in ["pooler", "unpooler", "qkv_gate", "o"]:
        comp = compress_nat(weights[name])
        S, KB, K, N = comp["S"], comp["KB"], comp["K"], comp["N"]
        built = {}
        for c in cfgs[name]:
            built[c] = (wg_units(comp["units"], c[0]), plan_wg4(S, KB, c[0], c[1], comp["rows"], comp["cols"], comp["hb"]).to(dev), cntall[ci * 4096:(ci + 1) * 4096])
            ci += 1
        for m in (128, 256):
            xin = torch.randn(m, K, device=dev).to(torch.bfloat16)
            o_ = torch.empty((m, N), dtype=torch.bfloat16, device=dev)
            wl = weights[name]
            fns, names = [], []
            TT = (m + 127) // 128
            for (nwg, spl, db), (un, esc, cn) in built.items():
                if (S // (4 * nwg)) * spl * TT > 132:
                    continue
                fns.append(lambda un=un, esc=esc, nwg=nwg, spl=spl, db=db, cn=cn: e4.wg4_run(un, xin, o_, esc, ws, cn, KB, spl, comp["base"], comp["base"], 128, nwg, 0, 0, nodbg, 1, db))
                names.append(f"w{nwg}s{spl}{'d' if db else ''}")
            ref = xin.double() @ wl.double().t()
            for nm, f in zip(names, fns):
                f(); torch.cuda.synchronize()
                err = float((o_.double() - ref).norm() / ref.norm())
                if err > 5e-3:
                    print(f"  !! {name} m={m} {nm} err {err:.2e}", flush=True)
            fns.append(lambda: torch.mm(xin, wl.t())); names.append("cublas")
            ts = _time([_graph(f) for f in fns] + [gfix])
            print(f"m={m} {name:8s} | " + " | ".join(f"{n_} {t - ts[-1]:.2f}" for n_, t in zip(names, ts[:-1])), flush=True)
    # router via wg (atomic split-K version), m = 128 / 256
    r = weights["router"]
    hi = r.to(torch.bfloat16); lo = (r - hi.float()).to(torch.bfloat16)
    ch, cl = compress_nat(hi), compress_nat(lo)
    S, KB = ch["S"], ch["KB"]
    units = torch.stack([ch["units"], cl["units"]], dim=2).reshape(S, 2 * KB, 1536).contiguous()
    rows = torch.cat([ch["rows"], cl["rows"]]); cols = torch.cat([ch["cols"], cl["cols"]]); hb = torch.cat([ch["hb"], cl["hb"]])
    part = torch.cat([torch.zeros_like(ch["rows"]), torch.ones_like(cl["rows"])])
    colsp = (cols // 64) * 128 + part * 64 + (cols % 64)
    un1 = wg_units(units, 1)
    ws2 = torch.zeros(8192 * 256, dtype=torch.float32, device=dev); cnt2 = torch.zeros(4096, dtype=torch.int32, device=dev)
    hi_t, lo_t = hi.t().contiguous(), lo.t().contiguous()
    plans = {spl: plan_wg(S, 2 * KB, 1, spl, rows, colsp, hb).to(dev) for spl in (16, 32)}
    for m in (16, 32, 128, 256):
        xin = torch.randn(m, 8192, device=dev).to(torch.bfloat16)
        o_ = torch.empty((m, 256), dtype=torch.float32, device=dev)
        nt = 64 if m <= 64 else 128
        fns, names = [], []
        for spl in (16, 32):
            TT = (m + nt - 1) // nt
            if 4 * spl * TT > 132:
                continue
            fns.append(lambda spl=spl: e1.wg_run(un1, xin, o_, plans[spl], ws2, cnt2, 2 * KB, spl, ch["base"], cl["base"], nt, 1, 1, 0, nodbg, 2))
            names.append(f"wgr s{spl}")
        def cub():
            acc = torch.mm(xin, hi_t, out_dtype=torch.float32); acc += torch.mm(xin, lo_t, out_dtype=torch.float32); return acc
        fns.append(cub); names.append("cublas2")
        ts = _time([_graph(f) for f in fns] + [gfix])
        print(f"m={m} router   | " + " | ".join(f"{n_} {t - ts[-1]:.2f}" for n_, t in zip(names, ts[:-1])), flush=True)
    print(f"probe done {time.time() - t0:.0f}s", flush=True)
    st2 = {name: w.contiguous() for name, w in weights.items()}
    st2["router_hi_t"] = hi_t
    st2["router_lo_t"] = lo_t
    return st2
'''
g = open(root + 'probe/gen_probe12.py').read()
pre = g[g.index("out = f'''") + len("out = f'''"):g.index("def prepare(weights: Weights):")]
post = g[g.index("def kernel_fn(data: Inputs, st)"):g.rindex("'''")]
pre = pre.replace('{wgsrc}', '@@WG@@').replace('{wgpy}', '@@WGPY@@').replace('{{', '{').replace('}}', '}')
pre = pre.replace('WG_SRC = r"""@@WG@@"""', 'WG_SRC = r"""@@WG@@"""\nWG4_SRC = r"""@@WG4@@"""').replace("Probe run 12", "Probe run 13")
post = post.replace('{{', '{').replace('}}', '}')
out = pre + body + "\n\n" + post
out = out.replace('@@WG4@@', wg4src).replace('@@WG@@', wgsrc).replace('@@WGPY@@', wgpy)
open(root + 'probe/probe13.py', 'w').write(out)
print('ok', len(out))
