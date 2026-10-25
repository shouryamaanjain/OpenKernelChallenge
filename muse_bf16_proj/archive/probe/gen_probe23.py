# probe23 (check run) = v37 + H200 attribution of mk's overhead at m=32 (compile-time ablations) and cg timelines at m=128
import subprocess
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
subprocess.run(['python3', root + 'src/mk.py', 'src/sub37_tmpl.py', 'probe/_p23base.py'], check=True, cwd=root)
s = open(root + 'probe/_p23base.py').read()
s = s.replace('load_inline("muse_proj_v37"', 'load_inline("muse_probe23"')
s = s.replace('"-DMK_MORE"]', '"-DMK_MORE", "-DMK_ABLATE"]')
assert '"-DMK_ABLATE"' in s
probe = r'''

def _probe23(dev, weights, st):
    import time, statistics
    t_start = time.time()
    ext = _get_ext()
    print("P23 GPU", torch.cuda.get_device_name(dev), flush=True)
    FLB = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    def tg(gs, reps=25):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FLB.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    for layer, ch, abs_ in (("pooler", ("mk", 32, 4, 2), (0, 1, 16, 2, 4, 8, 7, 15)), ("unpooler", ("mk", 32, 4, 1), (0, 1, 16, 2, 4, 15)),
                            ("qkv_gate", ("mk", 32, 4, 3), (0, 1, 16, 2, 4, 8, 7, 15))):
        K = weights[layer].shape[1]; n = weights[layer].shape[0]
        x = torch.randn((32, K), device=dev).to(torch.bfloat16)
        o = torch.empty((32, n), dtype=torch.bfloat16, device=dev)
        esc = st["plans"][(layer, ch)]
        units, base, KB, S = st[layer + "_units"], st[layer + "_base"], st[layer + "_KB"], st[layer + "_S"]
        gs = []
        for ab in abs_:
            abl = 0 if ab == 0 else (256 | (ab << 9))
            gs.append(_graph(lambda abl=abl: ext.mk_run(units, x, o, esc, KB, S, base, ch[1], ch[2], ch[3], 3, base, 0, abl, st["nodbg"])))
        ts = tg(gs + [gfix])
        print(f"P23A mk {layer} m=32 {ch} ablations (1 esc, 16 esc loop only, 2 x ring, 4 epilogue, 8 mma): " + " | ".join(f"ab{ab} {t - ts[-1]:.2f}" for ab, t in zip(abs_, ts[:-1])), flush=True)
    # cg timelines (stamps 0 start 1 first 2 loopend 3 reduced 4 end)
    dbg = torch.zeros(8192, dtype=torch.int64, device=dev)
    for layer, ch in (("pooler", ("cg", 128, 2, 4, 3)), ("unpooler", ("cg", 128, 1, 4, 4)), ("qkv_gate", ("cg", 128, 3, 3, 4))):
        key = (layer, ch)
        if key not in st["plans"]:
            print("P23B skip", key, flush=True); continue
        K = weights[layer].shape[1]; n = weights[layer].shape[0]
        x = torch.randn((128, K), device=dev).to(torch.bfloat16)
        o = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
        units, base, KB, S = st[layer + "_nunits"], st[layer + "_base"], st[layer + "_KB"], st[layer + "_S"]
        G = S // 4 * ch[2]
        runs = []
        for rep in range(9):
            dbg.zero_(); FLB.sum(); torch.cuda.synchronize()
            ext.cg_run(units, x, o, st["plans"][key], KB, S, base, ch[1], ch[2], ch[3], ch[4], dbg); torch.cuda.synchronize()
            d = dbg.view(-1, 8)[:G, :8].cpu().double(); d = (d - d[:, 0].min()) / 1e3; runs.append(d)
        d = torch.stack(runs).median(dim=0).values
        print(f"P23B cg {layer} m=128 {ch}: " + " | ".join(f"{nm} {float(d[:, k].min()):.2f}/{float(d[:, k].median()):.2f}/{float(d[:, k].max()):.2f}"
              for k, nm in enumerate(["start", "first", "loopend", "reduced", "end", "pushed", "waited", "stored"]) if k < 5 or ch[2] > 1 or k == 7), flush=True)
    print(f"P23 done {time.time() - t_start:.0f}s", flush=True)

'''
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + probe.lstrip('\n') + '\n' + s[pi:]
s = s.replace('        del gs, outs\n    return st\n', '        del gs, outs\n    _probe23(dev, weights, st)\n    return st\n', 1)
assert '_probe23(dev, weights, st)' in s
open(root + 'probe/probe23.py', 'w').write(s)
print('wrote probe/probe23.py', len(s))
