# quick wq correctness check (no GPU lock: no timing). spec layer:m:NT:NWG:CL:WS:XS:DP:KQ
import os, sys, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch')
import reference as ref
from plan_wq import plan_wq
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v40.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
src = ('#define WQ_LIST(X) X(32, 1, 2, 16, 8, 2, 2) X(32, 1, 1, 16, 8, 2, 2) X(32, 1, 2, 16, 8, 2, 1)\n' + open('/work/muse_bf16_proj/src/wq.cu').read())
ext = load_inline("wqcorr3", cpp_sources="void wq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t NT, int64_t NWG, int64_t CL, int64_t WS, int64_t XS, torch::Tensor dbg, int64_t abl);",
                  cuda_sources=src, functions=["wq_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"], extra_ldflags=["-lcuda"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
for spec_ in sys.argv[1:]:
    layer, m, NT, NWG, CL, WS, XS, DP, KQ = [int(v) if i else v for i, v in enumerate(spec_.split(':'))]
    w = W[layer].contiguous(); n, K = w.shape
    cn = sub.compress_nat(w); S, KB = cn["S"], cn["KB"]
    un = sub.wg_units(cn["units"], NWG)
    esc = plan_wq(S, KB, NWG, CL, cn["rows"], cn["cols"], cn["hb"], sub.nat_lane_elem, KQ).cuda()
    x = torch.randn((m, K), device='cuda').to(torch.bfloat16)
    o = torch.full((m, n), float('nan'), dtype=torch.bfloat16, device='cuda')
    ext.wq_run(un, x, o, esc, KB, cn["base"], NT, NWG, CL, WS, XS, nodbg, (DP << 16) | (KQ << 20)); torch.cuda.synchronize()
    refo = x.double() @ w.double().t()
    d = (o.double() - refo)
    err = float(d.norm() / refo.norm())
    # which rows / tokens are wrong
    bad = (d.abs() > 1e-2 * refo.abs().max()).nonzero()
    print(spec_, f"err={err:.2e} bad={bad.shape[0]} first={bad[:6].tolist()}", flush=True)
    if bad.shape[0]:
        cols = bad[:, 1]
        print("   bad cols mod 64:", torch.bincount(cols % 64, minlength=64).nonzero().flatten().tolist()[:20], "rows (tokens):", torch.unique(bad[:, 0]).tolist()[:20])

# diagnose the last spec: per bad W row, its escapes (col, k-block, lane/elem) and the error explained by them
badrows = torch.unique(bad[:, 1]).cpu()
rows_e, cols_e = cn["rows"].cpu(), cn["cols"].cpu()
for r in badrows[:8].tolist():
    sel = (rows_e == r).nonzero().flatten()
    es = [(int(cols_e[i]), int(cols_e[i]) // 64) for i in sel]
    print(f"row {r}: strip {r // 16} g {r % 16}; escapes (col, kb): {es}")
