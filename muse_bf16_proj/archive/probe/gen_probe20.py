# probe20 = v27 (valid submission) + H200 measurements: why are the streaming kernels 1.4-2.3 us above pure streaming?
#   A. pure streaming 50 MB / 6.3 MB at pipeline depth R = 1, 2, 3, 4, 6, 8 units per warp
#   B. sk15 pooler m=1 (G=128) ablations (1 no escapes, 2 no x, 8 no epilogue) and depths R = 3..6, plus a timeline
#   C. mk pooler m=32 ablations (1 no x, 2 no mma, 4 no stores)
import subprocess
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
subprocess.run(['python3', root + 'src/mk.py', 'src/sub27_tmpl.py', 'probe/_p20base.py'], check=True, cwd=root)
s = open(root + 'probe/_p20base.py').read()
s = s.replace('load_inline("muse_proj_v27"', 'load_inline("muse_probe20"')
s = s.replace('extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DMK_MORE"]',
              'extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DMK_MORE", "-DSK_ABL", "-DSK_TL"]')
i = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
j = s.index('"""', i)
s = s[:j] + open(root + 'src/p20.cu').read() + r'''
torch::Tensor sk15_tl() {
  auto t = torch::empty({2048 * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), sk15::tl, sizeof(sk15::tl), 0, cudaMemcpyDeviceToDevice);
  return t;
}
''' + s[j:]
s = s.replace('void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);',
              'void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);\n'
              'void p20_stream(torch::Tensor w, torch::Tensor x, torch::Tensor tab, torch::Tensor tl, torch::Tensor sink, int64_t G, int64_t xb, int64_t xmod);\n'
              'torch::Tensor sk15_tl();')
s = s.replace('"rt2_run", "dg_run", "rtw_run"]', '"rt2_run", "dg_run", "rtw_run", "p20_stream", "sk15_tl"]')
probe = r'''

def _probe20(dev, weights, st):
    import time, statistics
    t_start = time.time()
    ext = _get_ext()
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    print("P20 GPU", torch.cuda.get_device_name(dev), "SMs", nsm, flush=True)
    FLB = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    sink = torch.zeros(4, device=dev)
    xbuf = torch.zeros(16, dtype=torch.uint8, device=dev)
    wbig = torch.randint(0, 255, (34000 * 1536,), dtype=torch.uint8, device=dev)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    empty_tl = torch.zeros(0, dtype=torch.int64, device=dev)
    def tab_of(G, units):
        t = torch.zeros(513, dtype=torch.int32)
        t[:G + 1] = torch.tensor([(i * units) // G for i in range(G + 1)], dtype=torch.int32)
        return t.to(dev)
    def tg(gs, reps=25):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                FLB.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    keep, gs, names = [], [], []
    for nm, units in (("50MB", 32768), ("6.3MB", 4096)):
        t = tab_of(128, units); keep.append(t)
        for R in (1, 2, 3, 4, 6, 8):
            gs.append(_graph(lambda t=t, R=R: ext.p20_stream(wbig, xbuf, t, empty_tl, sink, 128, R, 1))); names.append(f"{nm} R={R}")
    ts = tg(gs + [gfix])
    print("P20A depth (graph us - fixed): " + " | ".join(f"{n} {t_ - ts[-1]:.2f}" for n, t_ in zip(names, ts[:-1])), flush=True)
    print(f"P20A fixed graph (one tiny kernel) raw {ts[-1]:.2f}", flush=True)
    del wbig
    # B: sk15 pooler m=1
    comp_units, base, KB, S = st["pooler_units"], st["pooler_base"], st["pooler_KB"], st["pooler_S"]
    G = 128; spc = S // G
    esc = st["plans"][("pooler", ("sk15", 128, 3))]
    x = torch.randn((1, 8192), device=dev).to(torch.bfloat16)
    o = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
    gs, names = [], []
    for R, ab in ((3, 0), (3, 1), (3, 2), (3, 3), (3, 8), (3, 15), (4, 0)):
        f = lambda R=R, ab=ab: ext.sk15_run(comp_units, x, o, esc, KB, spc, base, base, G, R, 2, 0, ab)
        try:
            f(); torch.cuda.synchronize()
        except Exception as e:
            print("P20B skip", R, ab, str(e)[:80], flush=True); continue
        gs.append(_graph(f)); names.append(f"R{R} abl{ab}")
    ts = tg(gs + [gfix])
    print("P20B sk15 pooler m=1 (graph us - fixed): " + " | ".join(f"{n} {t_ - ts[-1]:.2f}" for n, t_ in zip(names, ts[:-1])), flush=True)
    for R in (3, 4):
        runs = []
        for rep in range(9):
            FLB.sum(); torch.cuda.synchronize()
            ext.sk15_run(comp_units, x, o, esc, KB, spc, base, base, G, R, 2, 0, 0); torch.cuda.synchronize()
            d = ext.sk15_tl().view(-1, 8)[:G, :5].cpu().double(); d = (d - d[:, 0].min()) / 1e3; runs.append(d)
        d = torch.stack(runs).median(dim=0).values
        print(f"P20B sk15 R={R} timeline: " + " | ".join(f"{nm} {float(d[:, k].min()):.2f}/{float(d[:, k].median()):.2f}/{float(d[:, k].max()):.2f}"
              for k, nm in enumerate(["start", "first", "loopend", "reduced", "end"])), flush=True)
    # C: mk pooler m=32 ablations
    ch = ("mk", 32, 4, 2)
    esc = st["plans"][("pooler", ch)]
    x = torch.randn((32, 8192), device=dev).to(torch.bfloat16)
    o = torch.empty((32, 4096), dtype=torch.bfloat16, device=dev)
    gs, names = [], []
    for R in (3, 4):
        for ab in (0, 1, 2, 3, 4, 7):
            f = lambda R=R, ab=ab: ext.mk_run(comp_units, x, o, esc, KB, S, base, 32, 4, 2, R, base, 0, ab, st["nodbg"])
            gs.append(_graph(f)); names.append(f"R{R} abl{ab}")
    ts = tg(gs + [gfix])
    print("P20C mk(32,4,2) pooler m=32 (graph us - fixed): " + " | ".join(f"{n} {t_ - ts[-1]:.2f}" for n, t_ in zip(names, ts[:-1])), flush=True)
    print(f"P20 done {time.time() - t_start:.0f}s", flush=True)

'''
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + probe.lstrip('\n') + '\n' + s[pi:]
s = s.replace('        del gs, outs\n    return st\n', '        del gs, outs\n    _probe20(dev, weights, st)\n    return st\n', 1)
assert '_probe20(dev, weights, st)' in s
open(root + 'probe/probe20.py', 'w').write(s)
print('wrote probe/probe20.py', len(s))
