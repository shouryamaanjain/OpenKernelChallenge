# probe22 (check run) = v30 + H200 machine facts for the m >= 128 designs:
#   A. DRAM streaming (50 MB, cold L2) with fewer CTAs: can 64..124 SMs saturate HBM?
#   B. L2-resident streaming (warm): aggregate L2 -> SM ingest vs number of CTAs
#   C. cluster co-residency on this GPU for cluster sizes 2, 3, 4, 8 (1 CTA / SM)
#   D. TMA multicast vs per-CTA loads of the same tiles (warm L2): does multicast raise effective ingest?
import subprocess
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
subprocess.run(['python3', root + 'src/mk.py', 'src/sub30_tmpl.py', 'probe/_p22base.py'], check=True, cwd=root)
s = open(root + 'probe/_p22base.py').read()
s = s.replace('load_inline("muse_proj_v30"', 'load_inline("muse_probe22"')
i = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
j = s.index('"""', i)
s = s[:j] + open(root + 'src/p22.cu').read() + s[j:]
s = s.replace('void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);',
              'void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);\n'
              'void p22_stream(torch::Tensor w, torch::Tensor sink, int64_t G, int64_t per, int64_t stride_units);\n'
              'void p22_coresident(torch::Tensor tl, int64_t G, int64_t CL, int64_t spin_ns);\n'
              'void p22_mcast(torch::Tensor x, torch::Tensor sink, int64_t G, int64_t CL, int64_t ntiles, int64_t rows, int64_t mode);')
s = s.replace('"rt2_run", "dg_run", "rtw_run"]', '"rt2_run", "dg_run", "rtw_run", "p22_stream", "p22_coresident", "p22_mcast"]')
probe = r'''

def _probe22(dev):
    import time, statistics
    t_start = time.time()
    ext = _get_ext()
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    print("P22 GPU", torch.cuda.get_device_name(dev), "SMs", nsm, flush=True)
    FLB = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    sink = torch.zeros(4, device=dev)
    wbig = torch.randint(0, 255, (34000 * 1536,), dtype=torch.uint8, device=dev)
    x0 = torch.zeros(1, device=dev)
    gfix = _graph(lambda: x0.add_(1))
    def tg(gs, reps=21, flush=True):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
                if flush: FLB.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    # A: DRAM streaming, 32768 units (50.3 MB), G CTAs
    Gs = [64, 72, 88, 96, 108, 116, 124, 128, 132]
    gs = [_graph(lambda G=G: ext.p22_stream(wbig, sink, G, 32768 // G, 32768 // G)) for G in Gs]
    ts = tg(gs + [gfix])
    print("P22A DRAM 50MB (graph us - fixed): " + " | ".join(f"G={G} {t - ts[-1]:.2f}" for G, t in zip(Gs, ts[:-1])), flush=True)
    # B: warm L2 streaming, every CTA reads the same 256 KB (171 units) region several times? -> per = 1024 units,
    #    region = first 16 MB repeated: stride 0 means all CTAs read units 0..per-1 (L2 hits after the first CTA)
    Gs = [32, 64, 96, 132]
    per = 683          # 1 MB per CTA
    gs = [_graph(lambda G=G: ext.p22_stream(wbig, sink, G, per, 0)) for G in Gs]
    for g in gs: g.replay()
    torch.cuda.synchronize()
    ts = tg(gs + [gfix], flush=False)
    print("P22B warm L2, 1 MB per CTA (graph us - fixed): " + " | ".join(f"G={G} {t - ts[-1]:.2f} ({G * per * 1536 / (t - ts[-1]) / 1e6:.2f} TB/s)" for G, t in zip(Gs, ts[:-1])), flush=True)
    # C: co-residency
    for CL in (2, 3, 4, 8):
        best = 0
        for n in range(max(1, nsm // CL - 8), nsm // CL + 1):
            G = n * CL
            tl = torch.zeros(G, dtype=torch.int64, device=dev)
            try:
                ext.p22_coresident(tl, G, CL, 20000); torch.cuda.synchronize()
            except Exception as e:
                print("P22C err", CL, n, str(e)[:80], flush=True); break
            d = tl.cpu()
            spread = float(d.max() - d.min()) / 1e3
            if spread < 10.0: best = n
        print(f"P22C cluster size {CL}: max co-resident clusters {best} ({best * CL} CTAs)", flush=True)
    # D: multicast, warm L2: x [128, 8192] bf16; G = 128 CTAs, 64 tiles of 128 x 64 (16 KB) each
    xb = torch.randn((128, 8192), device=dev).to(torch.bfloat16)
    gs, names = [], []
    for CL in (2, 4):
        G = 128 if CL == 2 else 116
        for mode in (0, 1):
            gs.append(_graph(lambda CL=CL, G=G, mode=mode: ext.p22_mcast(xb, sink, G, CL, 64, 128, mode))); names.append(f"CL={CL} G={G} {'mcast' if mode else 'each'}")
    for g in gs: g.replay()
    torch.cuda.synchronize()
    ts = tg(gs + [gfix], flush=False)
    print("P22D 64 x 16 KB tiles per CTA, warm L2 (graph us - fixed): " + " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])), flush=True)
    del wbig, FLB
    print(f"P22 done {time.time() - t_start:.0f}s", flush=True)

'''
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + probe.lstrip('\n') + '\n' + s[pi:]
s = s.replace('    _get_ext()\n    # autotune', '    _get_ext()\n    _probe22(dev)\n    # autotune', 1)
assert '_probe22(dev)' in s
open(root + 'probe/probe22.py', 'w').write(s)
print('wrote probe/probe22.py', len(s))
