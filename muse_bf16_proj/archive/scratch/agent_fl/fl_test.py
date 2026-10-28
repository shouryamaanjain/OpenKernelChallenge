# fl exactness + H100 timing vs the current rd picks (CUDA graph replays, L2 flushed before each replay, alternating order)
# usage (container): python scratch/agent_fl/fl_test.py [nobench] [layers=qkv_gate,pooler,o] [ms=1,8]
#   timing: flock /work/.gpu.lock timeout 900 python scratch/agent_fl/fl_test.py
#   env FLC: python literal dict {layer: [(NW, SPC, UPS, R, XM, ESR, SO, OB), ...]} overriding the default configs
import ast, hashlib, os, sys, statistics, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/agent_fl')
import reference as ref
from flpack import fl_stream, fl_cfg
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v91.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
_h = lambda t: hashlib.md5(str(t).encode()).hexdigest()[:10]   # stable extension names (hash() is salted per process)
FLAGS = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_NO_LEGACY", "-DD9_LAYOUT", "-DRD_ER4", "-DRD_ESR=16"]
args = dict(a.split('=', 1) for a in sys.argv[1:] if '=' in a)
nobench = 'nobench' in sys.argv
LAYERS = args.get('layers', 'qkv_gate,pooler,o').split(',')
MS = [int(v) for v in args.get('ms', '1,8').split(',')]
KBL = {"qkv_gate": 128, "pooler": 128, "o": 16}
# (NW, SPC, UPS, R, XM, ESR, SO, OB)
FLC = {
    "qkv_gate": [(16, 1, 2, 2, 1, 12, 0, 2), (16, 1, 2, 2, 0, 12, 0, 2)],
    "pooler": [(16, 2, 2, 2, 1, 12, 0, 1), (16, 2, 2, 2, 0, 12, 0, 1)],
    "o": [(16, 4, 2, 2, 1, 12, 0, 1), (16, 4, 2, 2, 0, 12, 0, 1)],
}
if 'FLC' in os.environ:
    FLC.update(ast.literal_eval(os.environ['FLC']))
# rd picks (v91 candidates): (MT, ST, WK, CS, code)
RDP = {"qkv_gate": (1, 1, 16, 1, 8389349), "pooler": (1, 1, 16, 1, 8389349), "o": (1, 2, 8, 1, 8388709)}
# --- build: fl (instantiation list from the configs) and rd (the picks)
fll = []
for layer in LAYERS:
    for c in FLC[layer]:
        NW, SPC, UPS, R, XM, ESR, SO, OB = c[:8]
        t = f"X({NW}, {SPC}, {KBL[layer] * SPC // NW}, {UPS}, {R}, {XM}, {ESR}, {SO}, {OB}, {c[8] if len(c) > 8 else 0}, {c[9] if len(c) > 9 else 0})"
        if t not in fll: fll.append(t)
extra = os.environ.get('FLFLAGS', '').split()
flext = load_inline("fl_t" + _h(" ".join(fll + extra)), cpp_sources="void fl_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t base, int64_t cfg);",
                    cuda_sources="#define FL_LIST(X) " + " ".join(fll) + "\n" + open('/work/muse_bf16_proj/src/fl.cu').read(),
                    functions=["fl_run"], extra_cuda_cflags=FLAGS + extra, verbose=False)
rdl = []
for layer in LAYERS:
    MT, ST, WK, CS, code = RDP[layer]
    t = f"RDX({MT}, {ST}, {WK}, {CS}, {KBL[layer] // (CS * WK)}, {code})"
    if t not in rdl: rdl.append(t)
rdext = load_inline("flrd_" + _h(" ".join(rdl)), cpp_sources="void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);",
                    cuda_sources=f"#define RD_XLIST {' '.join(rdl)}\n" + open('/work/muse_bf16_proj/src/rd.cu').read(), functions=["rd_run"],
                    extra_cuda_cflags=FLAGS, verbose=False)
print("built: fl", fll, "| rd", rdl, flush=True)
dev = 'cuda'
W = ref.generate_weights(ref.WEIGHTS_SEED)
runs = {}      # (layer, name) -> fn(x, out)
for layer in LAYERS:
    w = W[layer].contiguous()
    N, K = w.shape
    comp = sub.compress_bf16(w)
    S, KB = comp["S"], comp["KB"]
    rows, cols, hb, lb = (comp[k].cpu() for k in ("rows", "cols", "hb", "lb"))
    for c in FLC[layer]:
        NW, SPC, UPS, R, XM, ESR, SO, OB = c[:8]
        try:
            stream = fl_stream(comp, NW, SPC, UPS, ESR, SO, c[9] if len(c) > 9 else 0).to(dev)
        except AssertionError as e:
            print(f"{layer} fl{c}: skipped ({e})"); continue
        cfg = fl_cfg(*c)
        runs[(layer, f"fl{c}")] = (lambda x, out, s_=stream, cfg_=cfg, b_=comp["base"]: flext.fl_run(s_, x, out, b_, cfg_))
    MT, ST, WK, CS, code = RDP[layer]
    KU = KB // CS // WK
    ur = comp["units"].view(S, 1, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous().to(dev)
    er = sub.plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, 1).to(dev)
    runs[(layer, f"rd{RDP[layer]}")] = (lambda x, out, u_=ur, e_=er, KB_=KB, b_=comp["base"], p_=RDP[layer]: rdext.rd_run(u_, x, out, e_, KB_, b_, p_[0], p_[1], p_[2], p_[3], 1, p_[4]))
# --- exactness: random rows (rel err vs FP64), probe rows at escape columns and at random columns (exact vs bf16(FP64))
bad = 0
for (layer, name), fn in runs.items():
    w = W[layer]
    N, K = w.shape
    ecols = sub.compress_bf16(w.contiguous())["cols"].tolist()
    res = []
    for m in sorted(set(MS + ([2, 3, 5, 7] if 8 in MS else []))):
        for trial in range(3):
            g = torch.Generator(device=dev).manual_seed(100 + 10 * m + trial)
            x = torch.randn((m, K), generator=g, device=dev)
            if trial > 0:
                for i in range(m):
                    if trial == 1 or i % 2 == 0:
                        x[i].zero_()
                        col = ecols[(i * 7 + 13 * m) % len(ecols)] if trial == 1 else int(torch.randint(K, (1,), generator=g, device=dev))
                        x[i, col] = 2.0 ** (3 + i % 5) * (1 if i % 3 else -1)
            x = x.to(torch.bfloat16)
            out = torch.full((m, N), float('nan'), dtype=torch.bfloat16, device=dev)
            try:
                fn(x, out); torch.cuda.synchronize()
            except RuntimeError as e_:
                res.append(f"m{m}t{trial}:n/a"); break
            r = x.double() @ w.double().t()
            d = float((out.double() - r).norm() / r.norm())
            ok = d < 5e-3 and not torch.isnan(out.float()).any()
            pr = ((x != 0).sum(-1) == 1).nonzero().flatten()
            dp = float((out[pr].double() - r[pr].to(torch.bfloat16).double()).abs().max()) if len(pr) else 0.0
            ok = ok and dp == 0.0
            bad += not ok
            res.append(f"m{m}t{trial}:{'ok' if ok else f'BAD(rel {d:.1e} probe {dp:.1e})'}")
    print(f"{layer} {name}: " + " ".join(res), flush=True)
print("exactness bad", bad, flush=True)
if bad or nobench:
    sys.exit(0)
# --- timing (H100): graph replays after an L2 flush, alternating order; t = median - trivial graph
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    gg = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gg): fn()
    torch.cuda.synchronize(); return gg
def tg(gs, reps):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device=dev); gfix = graph(lambda: z.add_(1))
reps = int(args.get('reps', '41')); rounds = int(args.get('rounds', '5'))
for layer in LAYERS:
    N, K = W[layer].shape
    for m in MS:
        x = torch.randn((m, K), device=dev).to(torch.bfloat16)
        gs, names, keep = [], [], []
        for (ly, name), fn in runs.items():
            if ly != layer: continue
            out = torch.empty((m, N), dtype=torch.bfloat16, device=dev); keep.append(out)
            gs.append(graph(lambda fn=fn, out=out: fn(x, out))); names.append(name)
        allg = gs + [gfix]
        tg(allg, 5)
        res = [tg(allg, reps) for _ in range(rounds)]
        for i, n_ in enumerate(names):
            v = sorted(r[i] - r[-1] for r in res)
            print(f"{layer} m={m}: {statistics.median(v):6.2f} us [{v[0]:.2f}..{v[-1]:.2f}]  {n_}", flush=True)
