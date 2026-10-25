# sk18 (stream-K skinny, m <= 8) vs the v20 kernels and cuBLAS: correctness (judge checks) and graph timing, cold L2.
import os, sys, importlib.util, statistics, fcntl, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v20.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
ABL = int(os.environ.get("SK18_ABL", "0"))
ext18 = load_inline(f"sk18test{ABL}", cpp_sources="void sk18_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor ws, int64_t KB, int64_t S, int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router);",
                    cuda_sources=open('/work/muse_bf16_proj/src/sk18.cu').read(), functions=["sk18_run"],
                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", f"-DSK18_ABL={ABL}"], verbose=False)
ext = sub._get_ext()
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
NSM = torch.cuda.get_device_properties(0).multi_processor_count


def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    return g


def tm(gs, reps=40):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a = torch.cuda.Event(enable_timing=True); b = torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


def plan_sk18(S, KB, G, rows, cols, hb, lb, part=None):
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
    i = torch.where(main, ns[c.clamp(max=G - 1)] + (strip - c_main * q) * KB + kb, us - sbeg[c.clamp(max=G - 1)])
    return sub._records(c, i % 16, i // 16, rows, cols, hb, lb, G)


def maxseg_sk18(S, KB, G):
    return 3 + S // G


ws = torch.zeros(512 * 8 * 16, dtype=torch.int64, device='cuda')
layers = sys.argv[1].split(',') if len(sys.argv) > 1 and sys.argv[1] else ['qkv_gate', 'o', 'pooler', 'unpooler', 'router']
ms = [int(v) for v in sys.argv[2].split(',')] if len(sys.argv) > 2 else [1, 8]
Gs = [int(v) for v in sys.argv[3].split(',')] if len(sys.argv) > 3 else [NSM]
V20 = {('qkv_gate', 1): ('sk15', 72, 4), ('qkv_gate', 8): ('sk16', 8, 2, 3, 16), ('pooler', 1): ('sk15', 128, 3),
       ('pooler', 8): ('sk16', 8, 2, 4, 16), ('o', 1): ('sk15', 128, 4), ('o', 8): ('sk15', 128, 4),
       ('unpooler', 1): ('sk15', 64, 3), ('unpooler', 8): ('sk16', 8, 1, 4, 16), ('router', 1): ('rt14',), ('router', 8): ('rt14',)}
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
for layer in layers:
    if layer == 'router':
        r = W['router']; hi = r.to(torch.bfloat16); lo = (r - hi.float()).to(torch.bfloat16)
        ch_, cl_ = sub.compress_bf16(hi), sub.compress_bf16(lo)
        S, KB = ch_['S'], 2 * ch_['KB']
        units = torch.stack([ch_['units'], cl_['units']], dim=2).reshape(S, KB, 1536).contiguous()
        base, baseb = ch_['base'], cl_['base']
        rows = torch.cat([ch_['rows'], cl_['rows']]).cpu(); cols = torch.cat([ch_['cols'], cl_['cols']]).cpu()
        hb = torch.cat([ch_['hb'], cl_['hb']]).cpu(); lb = torch.cat([ch_['lb'], cl_['lb']]).cpu()
        part = torch.cat([torch.zeros_like(ch_['rows']), torch.ones_like(cl_['rows'])]).cpu()
    else:
        comp = sub.compress_bf16(W[layer])
        units, base, baseb = comp['units'], comp['base'], comp['base']
        S, KB = comp['S'], comp['KB']
        rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
        part = None
    for m in ms:
        Sl = 64 if (layer == 'unpooler' and m <= 8) else S
        keep = rows < Sl * 16
        r_, c_, h_, l_ = rows[keep], cols[keep], hb[keep], lb[keep]
        p_ = part[keep] if part is not None else None
        data = ref.generate_input(m, layer, seed=11 + m)
        x = data['x']; n = data['config']['n']
        odt = torch.float32 if layer == 'router' else torch.bfloat16
        fns, names = [], []
        for G in Gs:
            ms_ = maxseg_sk18(Sl, KB, G)
            msi = ms_
            esc = plan_sk18(Sl, KB, G, r_, c_, h_, l_, p_).cuda()
            for R in ((3, 4) if msi <= 4 else (3,)):
                o = torch.empty((m, n), dtype=odt, device='cuda')
                f = (lambda o=o, esc=esc, G=G, R=R, msi=msi: ext18.sk18_run(units, x, o, esc, ws, KB, Sl, base, baseb, G, R, msi, 1 if layer == 'router' else 0))
                ok = True
                for rep in range(3):
                    o.zero_(); f(); torch.cuda.synchronize()
                    okr, msg = ref.check_implementation(data, o, W)
                    ok = ok and okr
                if not ok: print('  FAIL', layer, m, G, R, msg)
                fns.append(f); names.append(f"sk18 G{G} R{R}" + ("" if ok else "!!"))
        # v20 kernel for this shape
        ch = V20[(layer, 1 if m <= 1 else 8)]
        st = {layer: W[layer], 'plans': {}}
        if ch[0] == 'rt14':
            o2 = torch.empty((m, n), dtype=odt, device='cuda')
            fns.append(lambda o2=o2: ext.rt14_run(W['router'], x, o2)); names.append('v20 rt14')
        else:
            if ch[0] == 'sk15':
                e2 = sub.plan_sk15(Sl, KB, ch[1], r_, c_, h_, l_).cuda()
                spc = Sl // ch[1]
                o2 = torch.empty((m, n), dtype=odt, device='cuda')
                fns.append(lambda o2=o2, e2=e2, spc=spc, ch=ch: ext.sk15_run(units, x, o2, e2, KB, spc, base, base, ch[1], ch[2], spc, 0, 0))
            else:
                e2 = sub.plan_sk16(Sl, KB, ch[2], r_, c_, h_, l_, ch[4]).cuda()
                o2 = torch.empty((m, n), dtype=odt, device='cuda')
                fns.append(lambda o2=o2, e2=e2, ch=ch: ext.sk16_run(units, x, o2, e2, KB, base, base, ch[1], ch[2], ch[3], 0, ch[4]))
            names.append('v20 ' + ch[0])
        if layer == 'router':
            hT, lT = hi.t().contiguous(), lo.t().contiguous()
            fns.append(lambda: torch.mm(x, hT, out_dtype=torch.float32) + torch.mm(x, lT, out_dtype=torch.float32)); names.append('cublas2')
        else:
            wl = W[layer][:n]
            fns.append(lambda wl=wl: torch.mm(x, wl.t())); names.append('cublas')
        ts = tm([graph(f) for f in fns] + [gfix])
        print(f"{layer:9s} m={m}: " + " | ".join(f"{nm} {t - ts[-1]:.2f}" for nm, t in zip(names, ts[:-1])), flush=True)
