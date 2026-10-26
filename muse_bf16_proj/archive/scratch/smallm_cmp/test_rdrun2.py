# New o m=16 rd codes (XJ 3 / OPD / NEOP) through rd_run and the new rrt OPT variants through rrt_run (the submission
# launchers; src/rd.cu built with -DRD_KUC -DRD_KUC_MORE -DRD_SMALLM): FP64 check (reference.check_implementation)
# and one-hot rows bit-exact.
import os, sys, importlib.util
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__))); sys.path.insert(0, '/work/muse_bf16_proj')
os.environ.setdefault('TORCH_CUDA_ARCH_LIST', '9.0a')
import torch
import reference as ref
from torch.utils.cpp_extension import load_inline
from rdl import p40r_units, p40r_records, p40r_wr, p40t_units
spec = importlib.util.spec_from_file_location('sub55', '/work/muse_bf16_proj/sub_v55.py')
sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
CPP = ("void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);\n"
       "void rrt_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t MT, int64_t CS, int64_t WK, int64_t P);")
ext = load_inline("rdrun_smallm2", cpp_sources=CPP, cuda_sources=open('/work/muse_bf16_proj/src/rd.cu').read(), functions=["rd_run", "rrt_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_KUC", "-DRD_KUC_MORE", "-DRD_SMALLM",
                                     "-DRD_ER4", "-DD9_LAYOUT"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
npass = nfail = 0
def report(tag, ok, exact, msg):
    global npass, nfail
    npass += ok and exact; nfail += not (ok and exact)
    print(f"{tag:44s} check {ok} onehot-exact {exact}  {msg[:60]}", flush=True)
# rd: o m=16 (and o m=1 / 8 sanity)
for layer, m, cfgs in [('o', 16, [(2, 1, 4, 1, 4, 131683), (2, 1, 4, 1, 4, 133731), (2, 1, 4, 1, 4, 918051), (2, 1, 4, 1, 4, 920099),
                                  (2, 1, 4, 1, 4, 1123), (2, 2, 4, 1, 4, 49)]),
                       ('o', 1, [(1, 2, 8, 1, 2, 2149), (1, 2, 8, 1, 2, 101), (1, 2, 8, 1, 2, 229)])]:
    w = W[layer].contiguous(); n, K = w.shape
    comp = sub.compress_bf16(w); S, KB = comp['S'], comp['KB']
    rows, cols, hb, lb = comp['rows'].cpu(), comp['cols'].cpu(), comp['hb'].cpu(), comp['lb'].cpu()
    data = ref.generate_input(m, layer, seed=3)
    g = torch.Generator(device='cuda').manual_seed(5)
    xo = torch.zeros((m, K), device='cuda'); xo[torch.arange(m, device='cuda'), torch.randperm(K, generator=g, device='cuda')[:m]] = 4.0
    xo = xo.to(torch.bfloat16); refx = (xo.double() @ w.double().t()).to(torch.bfloat16)
    for mt, st, wk, cs, kuc, code in cfgs:
        wr = p40r_wr(code)
        ust = p40r_units(comp['units'], S, KB, wk, cs, wr)
        esc = p40r_records(S, KB, wk, cs, wr, rows, cols, hb, lb, sub._records).cuda()
        o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); oo = torch.empty_like(o)
        try:
            ext.rd_run(ust, data['x'], o, esc, KB, comp['base'], mt, st, wk, cs, 1, code)
            ext.rd_run(ust, xo, oo, esc, KB, comp['base'], mt, st, wk, cs, 1, code)
            torch.cuda.synchronize()
            ok, msg = ref.check_implementation(data, o, W); exact = bool(torch.equal(oo, refx))
        except Exception as e:
            ok, msg, exact = False, str(e), False
        report(f"rd_run {layer} m={m} ({mt},{st},{wk},{cs},{code})", ok, exact, msg)
# rrt: router m = 8 / 16 / 32
w = W['router'].contiguous()
hi = w.to(torch.bfloat16); lo = (w - hi.float()).to(torch.bfloat16)
bu = torch.stack([sub.bf16_units(hi), sub.bf16_units(lo)], dim=2).reshape(16, 256, 2048).cuda()
exact_w = hi.float() + lo.float()
RR = {8: [(16, 8, 4, 9), (16, 8, 4, 11), (16, 8, 4, 0), (16, 8, 8, 0), (16, 8, 1, 0), (16, 8, 4, 1), (16, 8, 4, 2), (16, 8, 4, 3),
          (16, 8, 4, 4), (16, 8, 4, 8), (16, 8, 4, 15), (16, 8, 8, 1), (16, 8, 8, 9), (16, 8, 1, 1)],
      16: [(16, 8, 4, 9), (16, 8, 4, 11), (16, 8, 4, 0), (16, 8, 1, 0), (16, 8, 4, 1), (16, 8, 4, 2), (16, 8, 4, 3), (16, 8, 4, 4),
           (16, 8, 4, 8), (16, 8, 4, 15), (16, 8, 1, 1)],
      32: [(16, 4, 4, 9), (16, 4, 4, 0), (16, 4, 4, 1), (16, 4, 4, 3)]}
for m, cfgs in RR.items():
    mt = 1 if m <= 8 else 2 if m <= 16 else 4
    data = ref.generate_input(m, 'router', seed=3)
    g = torch.Generator(device='cuda').manual_seed(5)
    xo = torch.zeros((m, 8192), device='cuda'); xo[torch.arange(m, device='cuda'), torch.randperm(8192, generator=g, device='cuda')[:m]] = 4.0
    xo = xo.to(torch.bfloat16); refx = xo.float() @ exact_w.t()
    for cs, wk, p, opt in cfgs:
        u = p40t_units(bu, cs, wk, rank_major=bool(opt & 4))
        o = torch.empty((m, 256), dtype=torch.float32, device='cuda'); oo = torch.empty_like(o)
        try:
            ext.rrt_run(u, data['x'], o, mt, cs, wk, p | (opt << 8)); ext.rrt_run(u, xo, oo, mt, cs, wk, p | (opt << 8))
            torch.cuda.synchronize()
            ok, msg = ref.check_implementation(data, o, W); exact = bool(torch.equal(oo, refx))
        except Exception as e:
            ok, msg, exact = False, str(e), False
        report(f"rrt_run router m={m} (rrt,{cs},{wk},{p | (opt << 8)}) opt {opt}", ok, exact, msg)
print(f"{npass} pass, {nfail} fail")
