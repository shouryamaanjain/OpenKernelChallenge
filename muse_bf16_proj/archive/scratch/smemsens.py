# does the dynamic smem size (L1 carveout) change a streaming kernel's speed? sk15 / sk18 on pooler m=1, G=128
import os, sys, importlib.util, statistics, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v20.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src15 = open('/work/muse_bf16_proj/src/sk15.cu').read().replace('namespace sk15', 'namespace sk15x').replace('sk15::', 'sk15x::').replace('void sk15_run(', 'void sk15x_run(int64_t extra, ')
src15 = src15.replace('kf<<<(int)G, 512, smem, st>>>', 'if (extra) cudaFuncSetAttribute(kf, cudaFuncAttributeMaxDynamicSharedMemorySize, smem + (int)extra); kf<<<(int)G, 512, smem + (int)extra, st>>>')
ext = load_inline("smemsens", cpp_sources="void sk15x_run(int64_t extra, torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t spc, int64_t base, int64_t baseb, int64_t G, int64_t R, int64_t maxseg, int64_t router, int64_t abl);",
                  cuda_sources=src15, functions=["sk15x_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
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
for name, G in (('pooler', 128), ('qkv_gate', 72)):
    comp = sub.compress_bf16(W[name]); S, KB = comp['S'], comp['KB']
    rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
    e15 = sub.plan_sk15(S, KB, G, rows, cols, hb, lb).cuda()
    spc = S // G
    x = ref.generate_input(1, name, seed=3)['x']
    o = torch.empty((1, S * 16), dtype=torch.bfloat16, device='cuda')
    fns, names = [], []
    for extra in (0, 16384, 32768, 49152, 65536):
        fns.append(lambda extra=extra: ext.sk15x_run(extra, comp['units'], x, o, e15, KB, spc, comp['base'], comp['base'], G, 3, spc, 0, 0)); names.append(f"+{extra // 1024}K")
    z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
    ts = tm([graph(f) for f in fns] + [gfix])
    print(name, " | ".join(f"{n} {t - ts[-1]:.2f}" for n, t in zip(names, ts[:-1])), flush=True)
