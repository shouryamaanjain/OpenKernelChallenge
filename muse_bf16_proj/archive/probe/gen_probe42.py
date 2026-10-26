# probe42 (check run): wq on the judge GPU (stream order, NT=256 setmaxnreg tiles, KQ/DP variants) + timelines.
# kernel_fn falls back to cuBLAS (CANDS cleared). usage: python3 probe/gen_probe33.py "spec,spec,..." "WQ_LIST entries" ["WQ_ABL_LIST entries"]
# spec = layer:m:NT:NWG:CL:WS:XS[:ABL[:DP[:KQ[:SO]]]]
import subprocess, sys
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
subprocess.run(['python3', root + 'src/mk.py', 'src/sub47_tmpl.py', 'probe/_p42base.py'], check=True, cwd=root)
s = open(root + 'probe/_p42base.py').read()
s = s.replace('load_inline("muse_proj_v47"', 'load_inline("muse_probe42"')
SPECS = sys.argv[1].split(',')
wq_src = '#define WQ_LIST(X) ' + sys.argv[2] + '\n'
if len(sys.argv) > 3 and sys.argv[3]:
    wq_src += '#define WQ_ABL_LIST(X) ' + sys.argv[3] + '\n'
wq_src += open(root + 'src/wq.cu').read()
probe = r'''

WQ33_CUDA = r"""@@WQ@@"""

def _stream_units(un, KB, CL):
    RG = un.shape[0]; WB = un.shape[2] * un.shape[3]; u3 = un.view(RG, KB, WB)
    KBm = max(((kp + 1) * KB) // CL - (kp * KB) // CL for kp in range(CL))
    st = torch.zeros((KBm, RG * CL, WB), dtype=un.dtype, device=un.device)
    for kp in range(CL):
        kb0, kb1 = (kp * KB) // CL, ((kp + 1) * KB) // CL
        st[:kb1 - kb0, kp::CL] = u3[:, kb0:kb1].permute(1, 0, 2)
    return st.contiguous()

def _probe33(dev, weights):
    import time, statistics
    t_start = time.time()
    ext = load_inline("wq_probe42", cpp_sources="void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl);",
                      cuda_sources=WQ33_CUDA, functions=["wq_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-DWQ_ABL"], extra_ldflags=["-lcuda"], verbose=False)
    print("P33 GPU", torch.cuda.get_device_name(dev), f"compiled {time.time() - t_start:.0f}s", flush=True)
    FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    def tg(gs, reps=15):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    z = torch.zeros(1, device=dev); gfix = _graph(lambda: z.add_(1))
    nodbg = torch.zeros(0, dtype=torch.int64, device=dev)
    dbg = torch.zeros(8 * 4096, dtype=torch.int64, device=dev)
    keep, cache, lt = [], {}, {}
    for spec_ in @@SPECS@@:
        if time.time() - t_start > 300:
            print("P33 budget exhausted", flush=True); break
        pr = spec_.split(':')
        layer, m, NT, NWG, CL, WS, XS = pr[0], int(pr[1]), int(pr[2]), int(pr[3]), int(pr[4]), int(pr[5]), int(pr[6])
        abl = int(pr[7]) if len(pr) > 7 else 0
        dp = int(pr[8]) if len(pr) > 8 else 2
        kq = int(pr[9]) if len(pr) > 9 else 1
        so = int(pr[10]) if len(pr) > 10 else 0
        xpf = int(pr[11]) if len(pr) > 11 else 0
        w = weights[layer].contiguous()
        if layer == 'unpooler' and m <= 8: w = w[:1024].contiguous()
        n, K = w.shape
        if (layer, n) not in cache: cache[(layer, n)] = compress_nat(w)
        cn = cache[(layer, n)]
        S, KB = cn["S"], cn["KB"]
        un = wg_units(cn["units"], NWG)
        if so: un = _stream_units(un, KB, CL)
        esc = plan_wq(S, KB, NWG, CL, cn["rows"], cn["cols"], cn["hb"], kq).to(dev)
        x = torch.randn((m, K), device=dev).to(torch.bfloat16)
        x[::8] = 0; x[::8, 3] = 2.0
        o = torch.empty((m, n), dtype=torch.bfloat16, device=dev); keep += [o, esc, un, x]
        code = abl | ((dp % 20) << 16) | (kq << 20) | (so << 24) | (((dp // 20) % 2) << 25) | (((dp // 40) % 2) << 26) | ((dp // 80) << 27) | (xpf << 28)
        f = (lambda d, un=un, x=x, o=o, esc=esc, NT=NT, NWG=NWG, CL=CL, WS=WS, XS=XS, code=code, KB=KB, cn=cn: ext.wq_run(un, x, o, esc, KB, cn["base"], NT, NWG, CL, WS, XS, d, code))
        try:
            f(nodbg); torch.cuda.synchronize()
        except Exception as e:
            print("P33", spec_, "failed", str(e)[:100], flush=True); continue
        refo = x.double() @ w.double().t()
        err = float((o.double() - refo).norm() / refo.norm())
        prb = float((o[::8].double() - refo[::8]).abs().max())
        G = (n // (64 * NWG)) * CL * ((m + NT - 1) // NT)
        runs = []
        for rep in range(5):
            dbg.zero_(); FL.sum(); torch.cuda.synchronize()
            f(dbg); torch.cuda.synchronize()
            d = dbg.view(-1, 8)[:G, :8].cpu().double(); d = (d - d[:, 0].min()) / 1e3; runs.append(d)
        d = torch.stack(runs).median(dim=0).values
        ob = torch.empty((m, n), dtype=torch.bfloat16, device=dev); keep.append(ob)
        ts = tg([_graph(lambda f=f: f(nodbg)), _graph(lambda x=x, w=w, ob=ob: torch.mm(x, w.t(), out=ob)), gfix])
        def col(k):
            v = d[:, k]; v = v[(v > -1e3) & (v < 1e3)]
            if v.numel() == 0: return "-"
            return f"{float(v.min()):.2f}/{float(v.median()):.2f}/{float(v.max()):.2f}"
        print(f"P33 {spec_} G={G} err={err:.1e} probe={prb:.0e} t={ts[0] - ts[2]:.2f} cublas={ts[1] - ts[2]:.2f} | first {col(1)} | loopend {col(2)} | red {col(3)} | end {col(4)}", flush=True)
    print(f"P33 done {time.time() - t_start:.0f}s", flush=True)

'''
probe = probe.replace('@@WQ@@', wq_src).replace('@@SPECS@@', repr(SPECS))
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + probe.lstrip('\n') + '\n' + s[pi:]
s = s.replace('    _get_ext()\n    # autotune', '    _probe33(dev, weights)\n    CANDS.clear()\n    # autotune', 1)
assert '_probe33(dev, weights)' in s
open(root + 'probe/probe42.py', 'w').write(s)
print('wrote probe/probe42.py', len(s))
