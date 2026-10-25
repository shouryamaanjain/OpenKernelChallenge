# probe24 (check run) = v36 + H200 facts for the m=128 kernel design:
#   A. W streaming (DRAM, 50 MB) + x tiles (L2, 16 KB TMA tiles per k-block): 64-row tiles (x = 2.7x W bytes) vs
#      128-row tiles (1.3x), x ring depth, cluster-2 multicast of x; W only / x only baselines
#   B. DSMEM push of a K-split epilogue: P bytes per CTA into the cluster partner (st.async), no other traffic
import subprocess
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
subprocess.run(['python3', root + 'src/mk.py', 'src/sub37_tmpl.py', 'probe/_p24base.py'], check=True, cwd=root)
s = open(root + 'probe/_p24base.py').read()
s = s.replace('load_inline("muse_proj_v37"', 'load_inline("muse_probe24"')
i = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
j = s.index('"""', i)
s = s[:j] + open(root + 'src/p24.cu').read() + s[j:]
s = s.replace('void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);',
              'void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);\n'
              'void p24_mix(torch::Tensor w, torch::Tensor x, torch::Tensor tl, torch::Tensor sink, int64_t G, int64_t ROWS, int64_t XS, int64_t MC, int64_t KBc, int64_t nkr, int64_t mode);\n'
              'void p24_push(torch::Tensor tl, torch::Tensor sink, int64_t G, int64_t P);')
s = s.replace('"rtw_run", "cg_run", "ok_run"]', '"rtw_run", "cg_run", "ok_run", "p24_mix", "p24_push"]')
assert '"p24_mix", "p24_push"]' in s
probe = r'''

def _probe24(dev):
    import time, statistics
    t_start = time.time()
    ext = _get_ext()
    print("P24 GPU", torch.cuda.get_device_name(dev), flush=True)
    FLB = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    sink = torch.zeros(4, device=dev)
    wbig = torch.randint(0, 255, (32768 * 1536 + 4096,), dtype=torch.uint8, device=dev)
    xb = torch.randn((128, 8192), device=dev).to(torch.bfloat16)
    tl = torch.zeros(4 * 256, dtype=torch.int64, device=dev)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    def tg(gs, reps=9):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FLB.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    G = 128
    cfgs = []
    cfgs.append(("rows=64 W only", (G, 64, 8, 0, 64, 2, 2)))
    cfgs.append(("rows=64 x only XS=8", (G, 64, 8, 0, 64, 2, 1)))
    for xs in (4, 8, 10):
        cfgs.append((f"rows=64 W+x XS={xs}", (G, 64, xs, 0, 64, 2, 0)))
    cfgs.append(("rows=64 W+x XS=8 multicast", (G, 64, 8, 1, 64, 2, 0)))
    cfgs.append(("rows=128 W+x XS=8", (G, 128, 8, 0, 32, 4, 0)))
    gs = []
    for n, a in cfgs:
        try:
            gs.append(_graph(lambda a=a: ext.p24_mix(wbig, xb, tl, sink, *a)))
        except Exception as e:
            print("P24 fail", n, str(e)[:100], flush=True); gs.append(None)
    ok = [(n, g) for (n, _), g in zip(cfgs, gs) if g is not None]
    ts = tg([g for _, g in ok] + [gfix])
    for (n, g), t in zip(ok, ts[:-1]):
        # per-CTA first-consumed / end from one cold run
        FLB.sum(); tl.zero_(); torch.cuda.synchronize(); g.replay(); torch.cuda.synchronize()
        d = tl.view(-1, 4)[:G].cpu().double(); t0 = d[:, 0].min()
        fi = ((d[:, 1] - t0) / 1e3).median(); en = (d[:, 2] - t0) / 1e3
        print(f"P24A {n:34s} {t - ts[-1]:6.2f} us | first {float(fi):.2f} | CTA end min/med/max {float(en.min()):.2f}/{float(en.median()):.2f}/{float(en.max()):.2f}", flush=True)
    # B: DSMEM push P bytes per CTA (cluster 2, all 132 SMs)
    res = []
    for P in (16384, 32768, 49152):
        gp = _graph(lambda P=P: ext.p24_push(tl, sink, 132, P))
        tt = tg([gp, gfix], reps=11)
        FLB.sum(); tl.zero_(); torch.cuda.synchronize(); gp.replay(); torch.cuda.synchronize()
        d = tl.view(-1, 4)[:132].cpu().double()
        sp = (d[:, 1] - d[:, 0]) / 1e3; rc = (d[:, 2] - d[:, 0]) / 1e3
        res.append(f"P={P // 1024}KB graph {tt[0] - tt[1]:.2f} us, issue {float(sp.median()):.2f}, received {float(rc.median()):.2f}/{float(rc.max()):.2f}")
    print("P24B DSMEM push (cluster 2, 132 CTAs): " + " | ".join(res), flush=True)
    del wbig, FLB
    print(f"P24 done {time.time() - t_start:.0f}s", flush=True)

'''
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + probe.lstrip('\n') + '\n' + s[pi:]
s = s.replace('    _get_ext()\n', '    _get_ext()\n    _probe24(dev)\n', 1)
assert '_probe24(dev)' in s
open(root + 'probe/probe24.py', 'w').write(s)
print('wrote probe/probe24.py', len(s))
