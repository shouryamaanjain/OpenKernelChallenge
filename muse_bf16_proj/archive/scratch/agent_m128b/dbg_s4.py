# single-launch debug of wqx S=4 (pooler m=128): run under compute-sanitizer
import os, sys, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m128'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m128b')
import reference as ref, wqg_host as wh, wqx_host as xh
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
ABL = int(sys.argv[1]) if len(sys.argv) > 1 else 134610944
src = "#define WQX_LIST(X) X(4, 3, 4, %d)\n" % ABL + open('/work/muse_bf16_proj/src/wqx_body.cu').read()
ext = load_inline("wqxdbg_%d" % (abs(hash(src)) % 10**8), cpp_sources="void wqx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs, torch::Tensor stg, torch::Tensor sync);",
                  cuda_sources=src, functions=["wqx_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-lineinfo"] + (["-DWQX_LLDBG"] if os.environ.get("LLDBG") else []), extra_ldflags=["-lcuda"])
W = ref.generate_weights(ref.WEIGHTS_SEED)
w = W["pooler"]; n, K = w.shape
cn = sub.compress_nat(w.contiguous()); KB = cn["KB"]; RT = n // 128; S = 4
starts = wh.wqg_starts(KB, S, 2, 0)
ust = wh.wqg_stream(sub.wg_units(cn["units"], 2), starts, 2)
esc = xh.plan_wqx(cn["S"], KB, starts, cn["rows"], cn["cols"], cn["hb"]).cuda()
kbs = torch.tensor(starts, dtype=torch.int64)
stg = torch.zeros(RT * 4 * 2 * 2 * 4096, dtype=torch.float32, device='cuda')
sync = torch.zeros(RT * S * 3, dtype=torch.int32, device='cuda')
x = ref.generate_input(128, "pooler", seed=3)["x"]
o = torch.empty((128, n), dtype=torch.bfloat16, device='cuda')
G = RT * S
dbg = torch.zeros(G * 16, dtype=torch.int64, device='cuda')
print("launching", ABL, flush=True)
for i in range(3):
    dbg.zero_()
    ext.wqx_run(ust, x, o, esc, KB, cn["base"], 4, 3, S, dbg, ABL, kbs, stg, sync)
    torch.cuda.synchronize()
    r = x.double() @ w.double().t()
    print(i, "relL2", float((o.double() - r).norm() / r.norm()), "ticks", sync[:4].tolist(), "ticks min/max", int(sync[:G].min()), int(sync[:G].max()), flush=True)
    d = dbg.view(G, 16).cpu()
    bad = (d[:, 11] > 0).nonzero().flatten().tolist()
    print("   LL timeouts in CTAs", bad[:20], [(int(d[b_, 8]), int(d[b_, 9]), int(d[b_, 10]), int(d[b_, 11]), int(d[b_, 12])) for b_ in bad[:6]], flush=True)
    ep_words = stg.view(torch.int32).view(-1, 2)[:, 1]
    print("   staging epochs: ", torch.bincount(ep_words.cpu().long().clamp(0, 9)).tolist(), flush=True)
