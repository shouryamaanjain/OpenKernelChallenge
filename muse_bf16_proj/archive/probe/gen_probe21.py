# probe21 = v29 (valid submission) + H200 timelines: rt2 (router m=8/16/32), sk16 (qkv m=8/16), mk (m=32, push
# epilogue), dg (m=128, relaxed barrier). Where do the 2-4 us above the streaming floor go?
import subprocess
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
subprocess.run(['python3', root + 'src/mk.py', 'src/sub29_tmpl.py', 'probe/_p21base.py'], check=True, cwd=root)
s = open(root + 'probe/_p21base.py').read()
s = s.replace('load_inline("muse_proj_v29"', 'load_inline("muse_probe21"')
s = s.replace('extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DMK_MORE"]',
              'extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DMK_MORE", "-DSK_TL", "-DRT2_TL"]')
i = s.index('CUDA_SRC = r"""') + len('CUDA_SRC = r"""')
j = s.index('"""', i)
s = s[:j] + r'''
torch::Tensor tl_get(int64_t which) {
  auto t = torch::empty({2048 * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  if (which == 16) cudaMemcpyFromSymbol(t.data_ptr(), sk16::tl, sizeof(sk16::tl), 0, cudaMemcpyDeviceToDevice);
  else cudaMemcpyFromSymbol(t.data_ptr(), rt2::tl, sizeof(rt2::tl), 0, cudaMemcpyDeviceToDevice);
  return t;
}
''' + s[j:]
s = s.replace('void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);',
              'void rt14_run(torch::Tensor w, torch::Tensor x, torch::Tensor out);\ntorch::Tensor tl_get(int64_t which);')
s = s.replace('"rt2_run", "dg_run", "rtw_run"]', '"rt2_run", "dg_run", "rtw_run", "tl_get"]')
probe = r'''

def _probe21(dev, weights, st):
    import time, statistics
    t_start = time.time()
    ext = _get_ext()
    FLB = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    dbg = torch.zeros(8192, dtype=torch.int64, device=dev)
    print("P21 GPU", torch.cuda.get_device_name(dev), flush=True)
    def summarize(d, names):
        return " | ".join(f"{nm} {float(d[:, k].min()):.2f}/{float(d[:, k].median()):.2f}/{float(d[:, k].max()):.2f}" for k, nm in enumerate(names) if nm)
    def timeline(run, fetch, G, names, reps=9):
        runs = []
        for rep in range(reps):
            FLB.sum(); torch.cuda.synchronize(); run(); torch.cuda.synchronize()
            d = fetch()[:G * 8].view(G, 8)[:, :len(names)].cpu().double()
            d = (d - d[:, 0].min()) / 1e3; runs.append(d)
        return torch.stack(runs).median(dim=0).values
    # A: rt2 router
    for m in (8, 16, 32):
        ch = ("rt2",)
        x = torch.randn((m, 8192), device=dev).to(torch.bfloat16)
        o = torch.empty((m, 256), dtype=torch.float32, device=dev)
        d = timeline(lambda: _run(st, "router", ch, x, o), lambda: ext.tl_get(2), 128, ["start", "present", "loopend", "epoch", "end"])
        print(f"P21A rt2 router m={m}: " + summarize(d, ["start", "present", "loopend", "epoch", "end"]), flush=True)
    # B: sk16 qkv
    for m, ch in ((8, ("sk16", 8, 2, 4, 16)), (16, ("sk16", 16, 2, 3, 16))):
        x = torch.randn((m, 8192), device=dev).to(torch.bfloat16)
        o = torch.empty((m, 2304), dtype=torch.bfloat16, device=dev)
        d = timeline(lambda: _run(st, "qkv_gate", ch, x, o), lambda: ext.tl_get(16), 72, ["start", "first", "loopend", "reduced", "end"])
        print(f"P21B sk16 qkv m={m} {ch}: " + summarize(d, ["start", "first", "loopend", "reduced", "end"]), flush=True)
    # C: mk m=32 (push epilogue): stamps 0 start 1 first 2 loopend 3 reduced 5 end 6 summed
    for layer, ch in (("pooler", ("mk", 32, 4, 2)), ("unpooler", ("mk", 32, 4, 1))):
        K = weights[layer].shape[1]; n = weights[layer].shape[0]
        x = torch.randn((32, K), device=dev).to(torch.bfloat16)
        o = torch.empty((32, n), dtype=torch.bfloat16, device=dev)
        esc = st["plans"][(layer, ch)]
        units, base, KB, S = st[layer + "_units"], st[layer + "_base"], st[layer + "_KB"], st[layer + "_S"]
        G = S // ch[2] * ch[3]
        run = lambda: ext.mk_run(units, x, o, esc, KB, S, base, ch[1], ch[2], ch[3], 3, base, 0, 0, dbg)
        def fetch():
            return dbg.clone()
        d = timeline(lambda: (dbg.zero_(), run()), fetch, G, ["start", "first", "loopend", "reduced", "", "end", "summed"])
        print(f"P21C mk {layer} m=32 {ch}: " + summarize(d, ["start", "first", "loopend", "reduced", "", "end", "summed"]), flush=True)
    # D: dg m=128: stamps 0 start 1 first 2 loopend 3 parted 4 end 5 recvd 6 stored
    for layer, cfg in (("pooler", (128, 144, 4, 4)), ("qkv_gate", (128, 80, 4, 8))):
        K = weights[layer].shape[1]; n = weights[layer].shape[0]
        x = torch.randn((128, K), device=dev).to(torch.bfloat16)
        o = torch.empty((128, n), dtype=torch.bfloat16, device=dev)
        G = ((n + cfg[1] - 1) // cfg[1]) * cfg[2]
        d = timeline(lambda: (dbg.zero_(), ext.dg_run(st[layer], x, o, *cfg, dbg)), lambda: dbg.clone(), G, ["start", "first", "loopend", "parted", "end", "recvd", "stored"])
        print(f"P21D dg {layer} m=128 {cfg}: " + summarize(d, ["start", "first", "loopend", "parted", "end", "recvd", "stored"]), flush=True)
    print(f"P21 done {time.time() - t_start:.0f}s", flush=True)

'''
pi = s.index('def prepare(weights: Weights):')
s = s[:pi] + probe.lstrip('\n') + '\n' + s[pi:]
s = s.replace('        del gs, outs\n    return st\n', '        del gs, outs\n    _probe21(dev, weights, st)\n    return st\n', 1)
assert '_probe21(dev, weights, st)' in s
open(root + 'probe/probe21.py', 'w').write(s)
print('wrote probe/probe21.py', len(s))
