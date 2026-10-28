# one launch of a wqg config for compute-sanitizer (racecheck / synccheck / memcheck); prints max |diff| on probe rows.
# usage: compute-sanitizer --tool racecheck python scratch/agent_m128/sanity.py layer:m:WS:XS:CL:S[:ABL[:SKEW]]
import os, sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_m128')
import reference as ref, wqg_host as wh
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
p = sys.argv[1].split(':'); layer, m, WS, XS, CL, S = p[0], *map(int, p[1:6]); ABL = int(p[6]) if len(p) > 6 else 0; SK = int(p[7]) if len(p) > 7 else 0
pre = f"#define WQG_LIST(X) X(2, {WS}, {XS}, {CL}, {S}, {ABL})\n"
ext = load_inline("wqgsan_" + str(abs(hash(pre + open('/work/muse_bf16_proj/src/wqg_body.cu').read())) % 10**8),
                  cpp_sources="void wqg_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, torch::Tensor stg, torch::Tensor sync, int64_t KB, int64_t base, int64_t KQ, int64_t WS, int64_t XS, int64_t CL, int64_t S, torch::Tensor dbg, int64_t abl, torch::Tensor kbs);",
                  cuda_sources=pre + open('/work/muse_bf16_proj/src/wqg_body.cu').read(), functions=["wqg_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT", "-lineinfo"], extra_ldflags=["-lcuda"], verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED); w = W[layer]; n, K = w.shape
cn = sub.compress_nat(w.contiguous()); KB = cn["KB"]; RT = n // 128
starts = wh.wqg_starts(KB, S, CL, SK)
ust = wh.wqg_stream(sub.wg_units(cn["units"], 2), starts); esc = wh.plan_wqg(cn["S"], KB, starts, cn["rows"], cn["cols"], cn["hb"]).cuda()
stg = torch.empty(max(1, RT * wh.nwr(S, CL) * 8 * 2048), device='cuda'); sync = torch.zeros(RT * S + RT * 8 * 32, dtype=torch.int32, device='cuda')
x = ref.generate_input(m, layer, seed=5)["x"]; o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda')
for r in range(int(os.environ.get("REPS", 2))):
    ext.wqg_run(ust, x, o, esc, stg, sync, KB, cn["base"], 2, WS, XS, CL, S, torch.zeros(0, dtype=torch.int64, device='cuda'), ABL, torch.tensor(starts, dtype=torch.int64))
torch.cuda.synchronize()
r64 = x.double() @ w.double().t()
print("relL2", float((o.double() - r64).norm() / r64.norm()), "probe-row max |diff|", float((o.double() - r64.to(torch.bfloat16).double())[((x != 0).sum(-1) == 1)].abs().max()))
