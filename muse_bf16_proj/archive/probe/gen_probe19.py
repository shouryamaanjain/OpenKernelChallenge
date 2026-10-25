# probe19 = v26 (a valid submission) + H200 measurements printed from prepare():
#   A. pure-streaming floors (graph timing, cold L2) for the weight sizes of the shapes
#   B. per-SM stream end times (which SMs are fast, how stable)
#   C. per-SM rate-balanced partition vs equal
#   D. x-like L2 traffic on top of the 50 MB stream
#   E. mk timelines (start / first / loopend / reduced / clustered / end) at m = 16 / 32
import subprocess
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
subprocess.run(['python3', root + 'src/mk.py', 'src/sub26_tmpl.py', 'probe/_p19base.py'], check=True, cwd=root)
s = open(root + 'probe/_p19base.py').read()
s = s.replace('load_inline("muse_proj_v26"', 'load_inline("muse_probe19"')
i = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
j = s.index('"""', i)
s = s[:j] + open(root + 'src/p19.cu').read() + s[j:]
s = s.replace('void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);',
              'void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);\n'
              'void p19_stream(torch::Tensor w, torch::Tensor x, torch::Tensor tab, torch::Tensor tl, torch::Tensor sink, int64_t G, int64_t xb, int64_t xmod);')
s = s.replace('"rt2_run", "dg_run", "rtw_run"]', '"rt2_run", "dg_run", "rtw_run", "p19_stream"]')
probe = r'''

def _probe19(dev, weights, st):
    import time, statistics, itertools
    t_start = time.time()
    ext = _get_ext()
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    print("P19 GPU", torch.cuda.get_device_name(dev), "SMs", nsm, flush=True)
    FLB = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    sink = torch.zeros(4, device=dev)
    xbuf = torch.randint(0, 255, (4 << 20,), dtype=torch.uint8, device=dev)
    wbig = torch.randint(0, 255, (34000 * 1536,), dtype=torch.uint8, device=dev)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    def tab_of(shares, units, by_sm):
        t = torch.zeros(513, dtype=torch.int32)
        tot, acc, cum = sum(shares), 0.0, [0]
        for v in shares:
            acc += v; cum.append(int(round(acc / tot * units)))
        t[:len(cum)] = torch.tensor(cum, dtype=torch.int32); t[512] = 1 if by_sm else 0
        return t.to(dev)
    def tg(gs, reps=25):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FLB.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    empty_tl = torch.zeros(0, dtype=torch.int64, device=dev)
    # A: floors
    sizes = [("pooler/unpooler 50.3MB", 32768), ("qkv 28.3MB", 18432), ("o 12.6MB", 8192), ("6.3MB", 4096)]
    keep = []
    gs, names = [], []
    for nm, units in sizes:
        for G in (nsm, 128):
            t = tab_of([1.0] * G, units, False); keep.append(t)
            gs.append(_graph(lambda t=t, G=G: ext.p19_stream(wbig, xbuf, t, empty_tl, sink, G, 0, 1))); names.append(f"{nm} G={G}")
    ts = tg(gs + [gfix])
    print("P19A floors (graph us, fixed subtracted): " + " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])), flush=True)
    # B: per-SM ends, 50.3 MB and 6.3 MB, equal shares by SM id
    rates = {}
    for nm, units in (("50MB", 32768), ("6MB", 4096)):
        G = nsm
        t = tab_of([1.0] * G, units, True)
        tl = torch.zeros(G * 4, dtype=torch.int64, device=dev)
        per = {}
        for rep in range(12):
            FLB.sum(); torch.cuda.synchronize(); ext.p19_stream(wbig, xbuf, t, tl, sink, G, 0, 1); torch.cuda.synchronize()
            d = tl.view(G, 4).cpu(); t0 = d[:, 1].min()
            for i in range(G):
                per.setdefault(int(d[i, 0]), []).append((float(d[i, 2] - t0) / 1e3, float(d[i, 3] - t0) / 1e3, float(d[i, 3] - d[i, 1]) / 1e3))
        sms = sorted(per)
        med_end = {s_: statistics.median(v[1] for v in per[s_]) for s_ in sms}
        med_dur = {s_: statistics.median(v[2] for v in per[s_]) for s_ in sms}
        med_first = statistics.median(statistics.median(v[0] for v in per[s_]) for s_ in sms)
        vals = sorted(med_end.values())
        runs = [[per[s_][r][1] for s_ in sms] for r in range(1, 12)]
        def corr(a, b):
            ma, mb = statistics.mean(a), statistics.mean(b)
            num = sum((p - ma) * (q - mb) for p, q in zip(a, b)); den = (sum((p - ma) ** 2 for p in a) * sum((q - mb) ** 2 for q in b)) ** 0.5
            return num / den if den else 0.0
        cs = statistics.mean(corr(a, b) for a, b in itertools.combinations(runs, 2))
        n = len(vals)
        print(f"P19B {nm}: per-SM end min {vals[0]:.2f} p10 {vals[n // 10]:.2f} p25 {vals[n // 4]:.2f} med {vals[n // 2]:.2f} p75 {vals[3 * n // 4]:.2f} p90 {vals[9 * n // 10]:.2f} max {vals[-1]:.2f} | first {med_first:.2f} | run corr {cs:.2f}", flush=True)
        print(f"P19B {nm} ends by smid: " + " ".join(f"{med_end[s_]:.1f}" for s_ in sms), flush=True)
        rates[nm] = [1.0 / max(med_dur[s_] - 1.0, 0.3) for s_ in range(nsm)]
    # C: rate-balanced by SM vs equal
    gs, names = [], []
    for nm, units, rk in (("50MB", 32768, "50MB"), ("28MB", 18432, "50MB"), ("6MB", 4096, "6MB")):
        r = rates[rk]
        for tn, tb in (("eq-block", tab_of([1.0] * nsm, units, False)), ("eq-sm", tab_of([1.0] * nsm, units, True)),
                       ("rate-sm", tab_of(r, units, True)), ("half-sm", tab_of([0.5 + 0.5 * v / statistics.mean(r) for v in r], units, True))):
            keep.append(tb)
            gs.append(_graph(lambda tb=tb: ext.p19_stream(wbig, xbuf, tb, empty_tl, sink, nsm, 0, 1))); names.append(f"{nm} {tn}")
    ts = tg(gs + [gfix])
    print("P19C balance: " + " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])), flush=True)
    # D: x-like L2 traffic per unit on top of the 50 MB stream (G = 128)
    gs, names = [], []
    t = tab_of([1.0] * 128, 32768, False); keep.append(t)
    for xb, xm in ((0, 1), (512, 1024), (1024, 512), (1536, 341)):   # xb=0 runs R=6; others R=4
        gs.append(_graph(lambda xb=xb, xm=xm: ext.p19_stream(wbig, xbuf, t, empty_tl, sink, 128, xb, xm))); names.append(f"x {xb}B/unit")
    ts = tg(gs + [gfix])
    print("P19D x traffic (50MB, G=128): " + " | ".join(f"{n} {t_ - ts[-1]:.2f}" for n, t_ in zip(names, ts[:-1])), flush=True)
    del wbig, FLB
    print(f"P19 done {time.time() - t_start:.0f}s", flush=True)


def _probe19_mk(dev, weights, st):
    import time, statistics
    t_start = time.time()
    ext = _get_ext()
    FLB = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    dbg = torch.zeros(8192, dtype=torch.int64, device=dev)
    for name, m, ch in (("pooler", 32, ("mk", 32, 4, 2, 4)), ("pooler", 32, ("mk", 32, 2, 1)), ("unpooler", 32, ("mk", 32, 4, 1, 4)),
                        ("unpooler", 16, ("mk", 16, 4, 1, 4)), ("pooler", 16, ("mk", 16, 4, 2))):
        key = (name, ch)
        if key not in st["plans"]:
            print("P19E skip", name, ch, flush=True); continue
        esc = st["plans"][key]
        units, base, KB, S = st[name + "_units"], st[name + "_base"], st[name + "_KB"], st[name + "_S"]
        K = weights[name].shape[1]; n = weights[name].shape[0]
        x = torch.randn((m, K), device=dev).to(torch.bfloat16)
        o = torch.empty((m, n), dtype=torch.bfloat16, device=dev)
        G = S // ch[2] * ch[3]
        runs = []
        for rep in range(9):
            dbg.zero_(); FLB.sum(); torch.cuda.synchronize()
            ext.mk_run(units, x, o, esc, KB, S, base, ch[1], ch[2], ch[3], ch[4] if len(ch) > 4 else 3, base, 0, 0, dbg); torch.cuda.synchronize()
            d = dbg.view(-1, 8)[:G, :6].cpu().double(); d = (d - d[:, 0].min()) / 1e3; runs.append(d)
        d = torch.stack(runs).median(dim=0).values
        print(f"P19E {name} m={m} {ch} G={G}: " + " | ".join(f"{nm} {float(d[:, k].min()):.2f}/{float(d[:, k].median()):.2f}/{float(d[:, k].max()):.2f}"
              for k, nm in enumerate(["start", "first", "loopend", "reduced", "clustered", "end"]) if nm != "clustered" or ch[3] > 1), flush=True)
    print(f"P19E done {time.time() - t_start:.0f}s", flush=True)

'''
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + probe.lstrip('\n') + '\n' + s[pi:]
# call the probes: streaming probe right after the extension is built, mk timelines after the tune
s = s.replace('    _get_ext()\n    # autotune', '    _get_ext()\n    _probe19(dev, weights, st)\n    # autotune', 1)
s = s.replace('        del gs, outs\n    return st\n', '        del gs, outs\n    _probe19_mk(dev, weights, st)\n    return st\n', 1)
assert '_probe19(dev, weights, st)' in s and '_probe19_mk(dev, weights, st)' in s
open(root + 'probe/probe19.py', 'w').write(s)
print('wrote probe/probe19.py', len(s))
