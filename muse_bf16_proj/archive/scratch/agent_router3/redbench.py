# agent_router3: reduction-primitive microbenchmark driver (see redbench.cu). Runs in the okc container.
# usage: flock /work/.gpu.lock timeout 600 python scratch/agent_router3/redbench.py
import os, sys, time, statistics, hashlib
import torch
from torch.utils.cpp_extension import load_inline
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
HERE = os.path.dirname(os.path.abspath(__file__))
src = '#include <torch/extension.h>\n#include <ATen/cuda/CUDAContext.h>\n' + open(HERE + '/redbench.cu').read()
CPP = 'void rb_run(torch::Tensor out, torch::Tensor ws, int64_t MODE, int64_t E, int64_t T, int64_t CL, int64_t S, int64_t reps);'
h = hashlib.sha256(src.encode()).hexdigest()[:10]
t0 = time.time()
ext = load_inline(f'rb_{h}', cpp_sources=CPP, cuda_sources=src, functions=['rb_run'],
                  extra_cuda_cflags=['-O3', '-gencode=arch=compute_90a,code=sm_90a'], extra_ldflags=['-lcuda'], verbose=False)
print(f'[build] {time.time() - t0:.0f}s', flush=True)

FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')


def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s):
        fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g):
        fn()
    torch.cuda.synchronize()
    return g


def tg(gs, reps=41, flush=True):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            if flush:
                FL.sum()
            a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record()
            ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]


def expected(m, E, T, S):
    t = torch.arange(m, device='cuda').view(m, 1)
    e = torch.arange(256, device='cuda').view(1, 256)
    out = torch.zeros(m, 256, device='cuda', dtype=torch.float64)
    for ks in range(S):
        out += ((ks * 7 + t * 3 + e) % 17).double() * 0.125
    return out.float()


CFG = [  # (mode, E, T, CL, m[, G])
    (8, 64, 128, 1, 128), (13, 64, 128, 1, 128), (12, 64, 128, 1, 128), (11, 64, 128, 1, 128), (14, 64, 128, 1, 128),
    (11, 64, 128, 1, 128, 64), (11, 64, 128, 1, 128, 32), (14, 64, 128, 1, 128, 64),
    (13, 32, 128, 1, 128), (11, 32, 128, 1, 128), (13, 64, 64, 1, 128), (11, 64, 64, 1, 128),
    (8, 128, 128, 1, 128), (13, 128, 128, 1, 128), (11, 128, 128, 1, 128), (11, 128, 64, 1, 128),
    (8, 64, 256, 1, 256), (13, 64, 256, 1, 256), (12, 64, 256, 1, 256), (11, 64, 256, 1, 256), (14, 64, 256, 1, 256),
    (11, 32, 256, 1, 256), (11, 64, 128, 1, 256), (11, 128, 128, 1, 256),
]
NAMES = {11: 'swz bulk2d rotated', 12: 'swz store(ws)', 13: 'swz stage only', 14: 'swz bulk2d in order', 8: 'empty', 9: 'stage only', 10: 'cluster barrier only', 0: 'red.f32', 1: 'red.v2', 2: 'red.v4', 3: 'bulk1d', 4: 'bulk2d', 5: 'store(ws)', 6: 'dsmem-st.async+red.v2', 7: 'dsmem-bulk+bulk2d'}
ws = torch.zeros(64 << 20, dtype=torch.float32, device='cuda')
z = torch.zeros(1, device='cuda')
rows = []
for cfg in CFG:
    mode, E, T, CL, m = cfg[:5]
    G = cfg[5] if len(cfg) > 5 else 128
    tiles = (256 // E) * (m // T)
    S = G // tiles
    out = torch.zeros(m, 256, device='cuda')
    try:
        ext.rb_run(out, ws, mode, E, T, CL, S, 1); torch.cuda.synchronize()
    except Exception as ex:
        print(f'mode {mode} E{E} T{T} CL{CL}: FAILED {str(ex)[:200]}', flush=True)
        continue
    ok = True if mode in (5, 8, 9, 10, 12, 13) else bool(torch.equal(out, expected(m, E, T, S)))
    rows.append((mode, E, T, CL, m, S, ok, out, tiles))
gs = [graph(lambda r=r: ext.rb_run(r[7], ws, r[0], r[1], r[2], r[3], r[5], 1)) for r in rows] + [graph(lambda: z.add_(1))]
tg(gs, 5)
res = [tg(gs) for _ in range(5)]
tf = statistics.median(r[-1] for r in res)
print(f'trivial graph {tf:.2f} us; t = median(graph) - trivial', flush=True)
for i, (mode, E, T, CL, m, S, ok, _, tiles) in enumerate(rows):
    t = statistics.median(r[i] for r in res) - tf
    nf = tiles * S * E * T
    print(f'  G={tiles * S:3d} m={m:3d} E={E:2d} T={T:3d} S={S:2d} CL={CL} {NAMES[mode]:24s} {"ok " if ok else "BAD"} t={t:6.2f} us  '
          f'partial {E * T * 4 // 1024:3d} KB/CTA, {nf / 1e6:.2f} M floats -> {nf / max(t, 1e-3) / 1e6:.3f} G floats/us', flush=True)
