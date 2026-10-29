# S=4 hang locator: stage stamps into pinned host memory, polled by the CPU while the kernel runs
import os, sys, time, torch, importlib.util
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m128'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m128b')
import reference as ref, wqg_host as wh, wqx_host as xh
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
ABL = int(os.environ.get("ABL", "134610944")); S = int(os.environ.get("S", "4")); LAYER = "pooler" if S == 4 else "unpooler"
src = "#define WQX_LIST(X) X(4, 3, %d, %d)\n" % (S, ABL) + open('/work/muse_bf16_proj/src/wqx_body.cu').read()
ext = load_inline("wqxdbgb_%d" % (abs(hash(src)) % 10**8), cpp_sources="void wqx_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t WS, int64_t XS, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs, torch::Tensor stg, torch::Tensor sync);",
                  cuda_sources=src, functions=["wqx_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-DWQX_S4DBG"], extra_ldflags=["-lcuda"])
W = ref.generate_weights(ref.WEIGHTS_SEED)
w = W[LAYER]; n, K = w.shape
cn = sub.compress_nat(w.contiguous()); KB = cn["KB"]; RT = n // 128; G = RT * S
starts = wh.wqg_starts(KB, S, 2, 0)
ust = wh.wqg_stream(sub.wg_units(cn["units"], 2), starts, 2)
esc = xh.plan_wqx(cn["S"], KB, starts, cn["rows"], cn["cols"], cn["hb"]).cuda()
kbs = torch.tensor(starts, dtype=torch.int64)
stg = torch.zeros(RT * 4 * 2 * 2 * 4096, dtype=torch.float32, device='cuda')
sync = torch.zeros(G * 3, dtype=torch.int32, device='cuda')
x = ref.generate_input(128, LAYER, seed=3)["x"]
o = torch.empty((128, n), dtype=torch.bfloat16, device='cuda')
dbg = torch.zeros(G * 16, dtype=torch.int64).pin_memory()
NL = int(os.environ.get("NL", "3"))
for i in range(NL):
    dbg.zero_()
    ext.wqx_run(ust, x, o, esc, KB, cn["base"], 4, 3, S, dbg, ABL, kbs, stg, sync)
    ev = torch.cuda.Event(); ev.record()
    t0 = time.time()
    while not ev.query() and time.time() - t0 < 20: time.sleep(0.05)
    d = dbg.view(G, 16)
    st0, st1, ep0 = d[:, 8].tolist(), d[:, 9].tolist(), d[:, 10].tolist()
    from collections import Counter
    if ev.query() and i % 10 != 9 and i != NL - 1: continue
    print(i, "done" if ev.query() else "HUNG", "stage(h0)", sorted(Counter(st0).items()), "stage(h1)", sorted(Counter(st1).items()), "ep", sorted(Counter(ep0).items()), flush=True)
    if not ev.query():
        bad = [b for b in range(G) if st0[b] != 7 or st1[b] != 7][:12]
        print("   stuck CTAs (b: stage h0/h1):", [(b, st0[b], st1[b]) for b in bad], flush=True)
        os._exit(1)
    r = x.double() @ w.double().t()
    print("   relL2", float((o.double() - r).norm() / r.norm()), flush=True)
