import importlib.util, sys, torch, fcntl, statistics as st
sys.path.insert(0, '/work/muse_bf16_proj')
spec = importlib.util.spec_from_file_location('m', 'scratch/runs34/pdiag_rtzy.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
ext = M._get_ext()
dev = 'cuda'
pkz = (torch.randn(256 * 8192 * 2, device=dev) * 0.01).to(torch.bfloat16)
with open('/work/.gpu.lock', 'w') as lf:
    fcntl.flock(lf, fcntl.LOCK_EX)
    for m, ch in ((256, ('rtzy', 2, 8, 7, 2, 3, 1, 0, 641)), (256, ('rtzy', 2, 8, 6, 2, 3, 1, 0, 1152)), (256, ('rtzy', 2, 8, 7, 2, 3, 1, 0, 4737)),
                  (128, ('rtzy', 1, 8, 8, 1, 3, 1, 0, 4737))):
        RW, KBC, OPT = ch[1], ch[2], ch[8]
        G = ((m + 127) // 128) * (8 // RW) * (128 // KBC) + (4 if OPT & 512 else 0)
        x = torch.randn(m, 8192, device=dev).to(torch.bfloat16); out = torch.empty(m, 256, device=dev, dtype=torch.float32)
        tl = torch.zeros(G * 16, dtype=torch.int64, device=dev)
        tk = torch.zeros(4096, dtype=torch.int32, device=dev); rd = torch.zeros(1024, dtype=torch.int32, device=dev)
        fl = torch.ones(64 << 20, dtype=torch.float32, device=dev)
        meds = {k: [] for k in (12, 13, 14, 15)}
        for r in range(21):
            tl.zero_(); fl.sum()
            ext.rtzy_run(pkz, x, out, tk, rd, tl, *ch[1:]); torch.cuda.synchronize()
            v = tl.view(G, 16)[4 if OPT & 512 else 0:]
            for k in meds: meds[k].append(float(v[:, k].double().median()))
        print(f"m={m} {ch}: clk after atomic {st.median(meds[12]):.0f} | barrier init {st.median(meds[13]):.0f} | after syncthreads {st.median(meds[14]):.0f} | issued point {st.median(meds[15]):.0f}", flush=True)
