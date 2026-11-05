"""Local debug of B-row loads at expert switches: per diagnostic shape, the consumers' load_b costs (x rows: count,
average cycles, share under 800 cycles = L1 hits; inter rows: readiness wait and row load) and, for builds with
g_tch, the loader's touch counters. usage: python tools/lbdbg.py sub_vNNlb.py"""
import sys, importlib.util, torch
import torch.utils.cpp_extension as ce
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref

spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
lt = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
ns = {}
exec(lt.split('WLOOP_SRC')[0].replace('@VARIANTS@', '[]').replace('@LAB_NAME@', 'dbg'), {'torch': torch}, ns)
HAS_T = 'g_tch' in sub.CUDA_SRC
sub.CPP_SRC += "\ntorch::Tensor get_lb();\n" + ("torch::Tensor get_tch();\n" if HAS_T else "")
sub.CUDA_SRC += r'''
torch::Tensor get_lb() { auto t = torch::zeros({132 * 8 * 8}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_lb, sizeof(long long) * 132 * 8 * 8, 0, cudaMemcpyDeviceToDevice); return t; }
'''
if HAS_T:
    sub.CUDA_SRC += r'''
torch::Tensor get_tch() { auto t = torch::zeros({132 * 4}, torch::dtype(torch::kInt64).device(torch::kCUDA));
  cudaMemcpyFromSymbol(t.data_ptr(), g_tch, sizeof(long long) * 132 * 4, 0, cudaMemcpyDeviceToDevice); return t; }
'''
_li = ce.load_inline


def li(name, cpp_sources, cuda_sources, functions, **kw):
    return _li(name + '_dbg', cpp_sources=cpp_sources, cuda_sources=cuda_sources,
               functions=functions + ['get_lb'] + (['get_tch'] if HAS_T else []), **kw)


sub.load_inline = li
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
m = sub._module()
flush = torch.ones(64 << 20, device='cuda')


def snap():
    lb = m.get_lb().view(132, 8, 8).double().clone()
    tc = m.get_tch().view(132, 4).double().clone() if HAS_T else torch.zeros(132, 4, dtype=torch.float64)
    return lb, tc


prev = snap()
for name, (bs, counts) in ns['_DIAG_COUNTS'].items():
    d = ns['_diag_inputs'](bs, counts, 'cuda')
    for rep in range(3):
        flush.sum(); torch.cuda.synchronize()
        sub.kernel_fn(d, st); torch.cuda.synchronize()
    cur = snap()
    dl, dt = cur[0] - prev[0], cur[1] - prev[1]
    prev = cur
    nw = 132 * 8 * 3
    n1, c1, fast = dl[:, :, 0].sum().item(), dl[:, :, 1].sum().item(), dl[:, :, 7].sum().item()
    n2, w2, r2 = dl[:, :, 2].sum().item(), dl[:, :, 3].sum().item(), dl[:, :, 4].sum().item()
    tl = (f' | loader per CTA-call: run touches {dt[:, 0].mean().item() / 3:4.1f}, next-run {dt[:, 1].mean().item() / 3:4.1f}, '
          f'none {dt[:, 2].mean().item() / 3:4.1f}') if HAS_T else ''
    print(f'{name:5s} x {n1 / nw:4.1f}/warp avg {c1 / max(n1, 1):5.0f} cyc fast {fast / max(n1, 1):4.2f} | inter {n2 / nw:4.1f}/warp '
          f'wait {w2 / max(n2, 1):5.0f} rows {r2 / max(n2, 1):5.0f} | total {(c1 + w2 + r2) / nw / 1755:.2f} us/warp' + tl, flush=True)
