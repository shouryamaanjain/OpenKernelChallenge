# repeated exactness of fl configs (many seeds, back-to-back launches without sync between them, random m <= 8):
# catches ring / barrier races that a single launch can miss. usage (container): python scratch/agent_fl/stress.py [iters]
import ast, hashlib, os, sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_fl')
import reference as ref
from flpack import fl_stream, fl_cfg
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
KBL = {"qkv_gate": 128, "pooler": 128, "o": 16}
CF = ast.literal_eval(os.environ.get('FLC', '{}'))
fll = " ".join(f"X({c[0]}, {c[1]}, {KBL[l] * c[1] // c[0]}, {c[2]}, {c[3]}, {c[4]}, {c[5]}, {c[6]}, {c[7]}, {c[8] if len(c) > 8 else 0}, {c[9] if len(c) > 9 else 0})" for l, cs in CF.items() for c in cs)
XF = os.environ.get('FLFLAGS', '').split()
ext = load_inline("fl_st" + hashlib.md5((fll + " ".join(XF)).encode()).hexdigest()[:10], cpp_sources="void fl_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t base, int64_t cfg);",
                  cuda_sources="#define FL_LIST(X) " + fll + "\n" + open('/work/muse_bf16_proj/src/fl.cu').read(), functions=["fl_run"],
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DD9_LAYOUT"] + XF, verbose=False)
iters = int(sys.argv[1]) if len(sys.argv) > 1 else 20
W = ref.generate_weights(ref.WEIGHTS_SEED)
bad = 0
for layer, cs in CF.items():
    w = W[layer].contiguous(); N, K = w.shape
    comp = sub.compress_bf16(w)
    ecols = comp["cols"].tolist()
    for c in cs:
        st = fl_stream(comp, *c[:3], c[5], c[6], c[9] if len(c) > 9 else 0).cuda()
        g = torch.Generator(device='cuda').manual_seed(11)
        jobs = []
        for it in range(iters):   # launch all, check after: overlapping launches stress the producer / consumer protocol
            m = int(torch.randint(1, 9, (1,), generator=g, device='cuda'))
            x = torch.randn((m, K), generator=g, device='cuda')
            for i in range(m):
                if (i + it) % 2 == 0:
                    x[i].zero_(); x[i, ecols[(7 * it + 3 * i) % len(ecols)]] = 2.0 ** (3 + i % 5)
            x = x.to(torch.bfloat16)
            out = torch.full((m, N), float('nan'), dtype=torch.bfloat16, device='cuda')
            try:
                ext.fl_run(st, x, out, comp["base"], fl_cfg(*c))
            except RuntimeError:
                continue   # shape that does not fit this configuration (smem x at large m)
            jobs.append((x, out, c))
        torch.cuda.synchronize()
        nb = 0
        for x, out, c_ in jobs:
            r = x.double() @ w.double().t()
            pr = ((x != 0).sum(-1) == 1).nonzero().flatten()
            ok = float((out.double() - r).norm() / r.norm()) < 5e-3 and not torch.isnan(out.float()).any()
            if len(pr): ok = ok and float((out[pr].double() - r[pr].to(torch.bfloat16).double()).abs().max()) == 0.0
            nb += not ok
            if not ok:
                d_ = (out.double() - r)
                rows_ = (d_.abs() > 1e-2 * r.abs().max()).nonzero()
                print(f"   FAIL m={x.shape[0]} rel {float(d_.norm() / r.norm()):.2e} probe rows {pr.tolist()} nan {bool(torch.isnan(out.float()).any())} bad (tok,row) {rows_[:8].tolist()} n {rows_.shape[0]}", flush=True)
                print(f"   per token bad counts {torch.bincount(rows_[:, 0], minlength=x.shape[0]).tolist()} strips {sorted(set((rows_[:, 1] // 16).tolist()))} max|d| {float(d_.abs().max()):.3e} max|r| {float(r.abs().max()):.3e}", flush=True)
                o2 = torch.full_like(out, float('nan')); ext.fl_run(st, x, o2, comp["base"], fl_cfg(*c_)); torch.cuda.synchronize()
                print(f"   rerun same x: rel {float((o2.double() - r).norm() / r.norm()):.2e}, identical to the bad run: {bool(torch.equal(o2, out))}", flush=True)
        bad += nb
        print(f"{layer} fl{c}: {len(jobs)} launches, bad {nb}", flush=True)
print("stress bad", bad)
