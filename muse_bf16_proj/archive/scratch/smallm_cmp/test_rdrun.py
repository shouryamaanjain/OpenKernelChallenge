# Every RDX configuration through the submission launcher rd_run (src/rd.cu built with -DRD_KUC -DRD_KUC_MORE
# -DRD_SMALLM, as a torch extension like the submission): exactness vs FP64 (reference.check_implementation incl.
# probe rows) and one-hot rows (output = bf16 weight column exactly). WR > 1 configs use the WR-aware packing.
import os, sys, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '/work/muse_bf16_proj')
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline
from rdl import p40r_units, p40r_records, p40r_wr
from variants import RD_VARIANTS
spec = importlib.util.spec_from_file_location('sub52', '/work/muse_bf16_proj/sub_v52.py')
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
CPP = "void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);"
ext = load_inline("rdrun_smallm1", cpp_sources=CPP, cuda_sources=open('/work/muse_bf16_proj/src/rd.cu').read(), functions=["rd_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_KUC", "-DRD_KUC_MORE", "-DRD_SMALLM",
                                     "-DRD_ER4", "-DD9_LAYOUT"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
cache, nok, nbad = {}, 0, 0
for (layer, m), vs in RD_VARIANTS.items():
    w = (W[layer][:1024] if (layer == 'unpooler' and m <= 8) else W[layer]).contiguous()
    n, K = w.shape
    if (layer, n) not in cache:
        cache[(layer, n)] = sub.compress_bf16(w)
    comp = cache[(layer, n)]
    S, KB = comp['S'], comp['KB']
    rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
    data = ref.generate_input(m, layer, seed=3)
    g = torch.Generator(device='cuda').manual_seed(5)
    xo = torch.zeros((m, K), device='cuda')
    xo[torch.arange(m, device='cuda'), torch.randperm(K, generator=g, device='cuda')[:m]] = -16.0
    xo = xo.to(torch.bfloat16)
    refx = (xo.double() @ w.double().t()).to(torch.bfloat16)
    for name, (mt, st, wk, cs, kuc, code) in vs:
        wr = p40r_wr(code)
        key = (layer, n, wk, cs, wr)
        if key not in cache:
            cache[key] = (p40r_units(comp['units'], S, KB, wk, cs, wr), p40r_records(S, KB, wk, cs, wr, rows, cols, hb, lb, sub._records).cuda())
        ust, esc = cache[key]
        o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
        oo = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
        try:
            ext.rd_run(ust, data['x'], o, esc, KB, comp['base'], mt, st, wk, cs, 1, code)
            ext.rd_run(ust, xo, oo, esc, KB, comp['base'], mt, st, wk, cs, 1, code)
            torch.cuda.synchronize()
            ok, msg = ref.check_implementation(data, o, W)
            exact = bool(torch.equal(oo, refx))
        except Exception as e:
            ok, msg, exact = False, str(e)[:120], False
        nok += ok and exact; nbad += not (ok and exact)
        print(f"{layer} m={m} {name:28s} code {code:6d}: check {ok} onehot-exact {exact}  {msg[:70]}", flush=True)
print(f"rd_run: {nok} pass, {nbad} fail")
