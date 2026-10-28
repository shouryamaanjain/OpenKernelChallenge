# probe50 (check run): H200 cluster placement map for the m=128 design space (CTAs at 1 or 2 per SM in clusters of
# 2 / 4 / 8): SMs used, CTAs-per-SM histogram, second-wave CTAs; 3 repeats each. kernel_fn is plain torch.
root = '/home/ubuntu/okc-work/muse_bf16_proj/'
src = open(root + 'probe/probe47.py').read()
cl = open(root + 'scratch/clplace/clplace.py').read()
ksrc = cl[cl.index("src = r'''") + len("src = r'''"):cl.index("'''", cl.index("src = r'''") + 10)]
i = src.index('SP_CUDA = r"""'); j = src.index('"""', i + 14) + 3
src = src[:i] + 'SP_CUDA = r"""' + ksrc + '"""' + src[j:]
i = src.index('def _probe(dev):'); j = src.index('def prepare(weights')
body = '''def _probe(dev):
    t0 = time.time()
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    ext = load_inline("clplace50", cpp_sources="void launch(torch::Tensor out, int64_t G, int64_t C, int64_t threads, int64_t smem, int64_t spin);",
                      cuda_sources=SP_CUDA, functions=["launch"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"])
    nsm = torch.cuda.get_device_properties(dev).multi_processor_count
    _p(f"CP GPU {torch.cuda.get_device_name(dev)} SMs {nsm} compiled {time.time() - t0:.0f}s")
    cases = [(128, 4, 640, 200000, "CL4 128 1/SM"), (128, 2, 640, 200000, "CL2 128 1/SM"), (132, 2, 640, 200000, "CL2 132 1/SM"),
             (128, 8, 640, 200000, "CL8 128 1/SM"), (120, 4, 640, 200000, "CL4 120 1/SM"), (124, 4, 640, 200000, "CL4 124 1/SM"),
             (256, 4, 320, 100000, "CL4 256 2/SM"), (256, 8, 320, 100000, "CL8 256 2/SM"), (144, 4, 320, 100000, "CL4 144 2/SM"),
             (126, 7, 640, 200000, "CL7 126 1/SM"), (108, 3, 640, 200000, "CL3 108 1/SM"), (144, 1, 640, 100000, "plain 144 2/SM")]
    for rep in range(3):
        for G, C, th, sm_, name in cases:
            out = torch.zeros(G * 2, dtype=torch.int64, device=dev)
            try:
                ext.launch(out, G, C, th, sm_, 20000); torch.cuda.synchronize()
            except Exception as e:
                _p(f"CP{rep} {name}: FAILED {str(e)[:60]}"); continue
            d = out.view(G, 2).cpu()
            sms, t = d[:, 0], d[:, 1] - d[:, 1].min()
            late = int((t > 10000).sum())
            cnt = torch.bincount(sms, minlength=nsm)
            hist = torch.bincount(cnt, minlength=4).tolist()
            _p(f"CP{rep} {name:16s} G={G:3d} C={C}: SMs {int((cnt > 0).sum()):3d} hist {hist[:4]} late {late}")
    print(f"CP done {time.time() - t0:.0f}s", flush=True)


'''
src = src[:i] + body + src[j:]
src = src.replace('[P47-END]', '[P50-END]').replace('probe47:', 'probe50:')
lines = [l for l in src.split('\n') if not l.startswith('CFGS = [') and not l.startswith('RCFGS = [')]
open(root + 'probe/probe50.py', 'w').write('\n'.join(lines))
print('wrote probe/probe50.py')
