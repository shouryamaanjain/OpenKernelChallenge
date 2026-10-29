# minimal wqq run (one config from argv: layer:m:WS:XS:NT:S:ABL) for compute-sanitizer / CUDA_LAUNCH_BLOCKING debugging
import os, sys, torch, importlib.util, fcntl
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m256')
import wqy_host as yh
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
p = sys.argv[1].split(':')
layer, m, WS, XS, NT, S, ABL = p[0], *map(int, p[1:7])
pre = f"#define WQQ_LIST(X) X({WS}, {XS}, {NT}, {ABL})\n"
src = open('/work/muse_bf16_proj/src/wqq_body.cu').read()
ext = load_inline("wqqdbg_" + str(abs(hash(pre + src)) % 10**8), cpp_sources="void wqq_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t WS, int64_t XS, int64_t NT, torch::Tensor dbg, int64_t abl, torch::Tensor rk, torch::Tensor stg, torch::Tensor cnt, torch::Tensor tick);",
                  cuda_sources=pre + src, functions=["wqq_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-lineinfo"], extra_ldflags=["-lcuda"])
_lk = open('/work/.gpu.lock', 'w'); fcntl.flock(_lk, fcntl.LOCK_EX)
W = ref.generate_weights(ref.WEIGHTS_SEED)
w = W[layer]; n, K = w.shape
cn = sub.compress_nat(w.contiguous()); KB = cn["KB"]; RT = n // 128
ranks, orders = yh.wqq_orders(KB, S, RT)
print("ranks", ranks, flush=True)
un = sub.wg_units(cn["units"], 2)
ust = yh.wqy_stream2(un, orders); esc = yh.plan_wqy2(cn["S"], KB, orders, cn["rows"], cn["cols"], cn["hb"]).cuda()
rk = torch.tensor(ranks, dtype=torch.int64)
stg = torch.zeros(RT * S * (NT // 8) * 256 * 8, dtype=torch.float32, device='cuda')
cnt = torch.zeros(RT, dtype=torch.int32, device='cuda'); tick = torch.zeros(RT * S, dtype=torch.int32, device='cuda')
x = ref.generate_input(m, layer, seed=3)["x"]
o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
nodbg = torch.zeros(0, dtype=torch.int64, device='cuda')
for it in range(2):
    ext.wqq_run(ust, x, o, esc, KB, cn["base"], WS, XS, NT, nodbg, ABL, rk, stg, cnt, tick)
    torch.cuda.synchronize()
    r64 = x.double() @ w.double().t()
    print(it, "relL2", float((o.double() - r64).norm() / r64.norm()), "cnt", cnt[:4].tolist(), flush=True)
