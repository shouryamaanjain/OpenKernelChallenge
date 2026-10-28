# the stress harness of scratch/agent_fl/stress.py applied to the current rd picks (many back-to-back launches, random m,
# probe rows at escape columns): does rd's ld.global.nc x path show the rare corruption fl's L1-x path showed?
import hashlib, os, sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
FLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_NO_LEGACY", "-DD9_LAYOUT", "-DRD_ER4", "-DRD_ESR=16"]
RDP = {"qkv_gate": (1, 1, 16, 1, 8389349), "o": (1, 2, 8, 1, 8388709)}
KBL = {"qkv_gate": 128, "o": 16}
rdl = " ".join(f"RDX({p[0]}, {p[1]}, {p[2]}, {p[3]}, {KBL[l] // (p[3] * p[2])}, {p[4]})" for l, p in RDP.items())
ext = load_inline("flrd_" + hashlib.md5(rdl.encode()).hexdigest()[:10], cpp_sources="void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);",
                  cuda_sources=f"#define RD_XLIST {rdl}\n" + open('/work/muse_bf16_proj/src/rd.cu').read(), functions=["rd_run"], extra_cuda_cflags=FLAGS, verbose=False)
iters = int(sys.argv[1]) if len(sys.argv) > 1 else 150
W = ref.generate_weights(ref.WEIGHTS_SEED)
bad = 0
for layer, p in RDP.items():
    w = W[layer].contiguous(); N, K = w.shape
    comp = sub.compress_bf16(w); S, KB = comp["S"], comp["KB"]
    MT, ST, WK, CS, code = p; KU = KB // CS // WK
    ur = comp["units"].view(S, 1, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous().cuda()
    er = sub.plan_rd_ve(S, KB, WK, CS, *(comp[k].cpu() for k in ("rows", "cols", "hb", "lb")), 1).cuda()
    ecols = comp["cols"].tolist()
    g = torch.Generator(device='cuda').manual_seed(11)
    jobs = []
    for it in range(iters):
        m = int(torch.randint(1, 9, (1,), generator=g, device='cuda'))
        x = torch.randn((m, K), generator=g, device='cuda')
        for i in range(m):
            if (i + it) % 2 == 0:
                x[i].zero_(); x[i, ecols[(7 * it + 3 * i) % len(ecols)]] = 2.0 ** (3 + i % 5)
        x = x.to(torch.bfloat16)
        out = torch.full((m, N), float('nan'), dtype=torch.bfloat16, device='cuda')
        ext.rd_run(ur, x, out, er, KB, comp["base"], MT, ST, WK, CS, 1, code)
        jobs.append((x, out))
    torch.cuda.synchronize()
    nb = 0
    for x, out in jobs:
        r = x.double() @ w.double().t()
        pr = ((x != 0).sum(-1) == 1).nonzero().flatten()
        ok = float((out.double() - r).norm() / r.norm()) < 5e-3 and not torch.isnan(out.float()).any()
        if len(pr): ok = ok and float((out[pr].double() - r[pr].to(torch.bfloat16).double()).abs().max()) == 0.0
        if not ok:
            d_ = out.double() - r
            print(f"   FAIL m={x.shape[0]} rel {float(d_.norm() / r.norm()):.2e}", flush=True)
        nb += not ok
    bad += nb
    print(f"{layer} rd{p}: {len(jobs)} launches, bad {nb}", flush=True)
print("rdstress bad", bad)
