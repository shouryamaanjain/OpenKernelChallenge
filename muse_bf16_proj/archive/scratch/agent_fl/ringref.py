# fl vs rd vs pure stream rings of the same shape (probe/sp_kernels.cu rp::tma / rp::ldg), same timing loop (H100).
# The H100 DRAM (3.35 TB/s) already caps rd at its stream floor, so the local figure of merit is fl's overhead over the
# pure ring with fl's shape (that ring ran 11.17-11.33 on the H200 for pooler vs rd ~12.2).
# usage (container, GPU lock): python scratch/agent_fl/ringref.py [layers=qkv_gate,pooler,o] [ms=1,8]
#   env FLC as in fl_test.py; env RINGS: python literal {layer: [(kind, A, B, C, ctas, nper, so), ...]}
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
LAYERS = args.get('layers', 'qkv_gate,pooler,o').split(',')
MS = [int(v) for v in args.get('ms', '1,8').split(',')]
KBL = {"qkv_gate": 128, "pooler": 128, "o": 16}
FLC = {
    "qkv_gate": [(16, 1, 2, 2, 1, 12, 0, 2), (16, 1, 2, 2, 0, 12, 0, 2)],
    "pooler": [(16, 2, 2, 2, 1, 12, 0, 1), (16, 2, 2, 2, 0, 12, 0, 1)],
    "o": [(16, 4, 2, 2, 1, 12, 0, 1), (16, 4, 2, 2, 0, 12, 0, 1)],
}
if 'FLC' in os.environ: FLC.update(ast.literal_eval(os.environ['FLC']))
# (kind 0 tma: A = bytes per chunk, B = slots, C = consumer warps | kind 1 ldg: A = depth, B = warps; ctas, nper, so)
RINGS = {
    "qkv_gate": [(0, 49152, 2, 16, 144, 4, 1), (0, 24576, 4, 16, 144, 8, 1), (1, 8, 16, 0, 144, 24, 0)],
    "pooler": [(0, 49152, 2, 16, 128, 8, 1), (0, 24576, 4, 16, 128, 16, 1), (1, 8, 16, 0, 128, 48, 0)],
    "o": [(0, 49152, 2, 16, 128, 2, 1), (0, 24576, 4, 16, 128, 4, 1), (1, 8, 16, 0, 128, 12, 0)],
}
if 'RINGS' in os.environ: RINGS.update(ast.literal_eval(os.environ['RINGS']))
RDP = {"qkv_gate": (1, 1, 16, 1, 8389349), "pooler": (1, 1, 16, 1, 8389349), "o": (1, 2, 8, 1, 8388709)}
fll, rdl, rpt, rpl = [], [], [], []
for layer in LAYERS:
    for c in FLC[layer]:
        t = f"X({c[0]}, {c[1]}, {KBL[layer] * c[1] // c[0]}, {c[2]}, {c[3]}, {c[4]}, {c[5]}, {c[6]}, {c[7]}, {c[8] if len(c) > 8 else 0}, {c[9] if len(c) > 9 else 0})"
        if t not in fll: fll.append(t)
    MT, ST, WK, CS, code = RDP[layer]
    t = f"RDX({MT}, {ST}, {WK}, {CS}, {KBL[layer] // (CS * WK)}, {code})"
    if t not in rdl: rdl.append(t)
    for r in RINGS[layer]:
        if r[0] == 0 and f"X({r[1]}, {r[2]}, {r[3]})" not in rpt: rpt.append(f"X({r[1]}, {r[2]}, {r[3]})")
        if r[0] == 1 and f"X({r[1]}, {r[2]})" not in rpl: rpl.append(f"X({r[1]}, {r[2]})")
extra = os.environ.get('FLFLAGS', '').split()
flext = load_inline("fl_t" + _h(" ".join(fll + extra)), cpp_sources="void fl_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, int64_t base, int64_t cfg);",
                    cuda_sources="#define FL_LIST(X) " + " ".join(fll) + "\n" + open('/work/muse_bf16_proj/src/fl.cu').read(),
                    functions=["fl_run"], extra_cuda_cflags=FLAGS + extra, verbose=False)
rdext = load_inline("flrd_" + _h(" ".join(rdl)), cpp_sources="void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);",
                    cuda_sources=f"#define RD_XLIST {' '.join(rdl)}\n" + open('/work/muse_bf16_proj/src/rd.cu').read(), functions=["rd_run"],
                    extra_cuda_cflags=FLAGS, verbose=False)
spsrc = open('/work/muse_bf16_proj/probe/sp_kernels.cu').read()
rpext = load_inline("flrp_" + _h(" ".join(rpt + rpl)),
                    cpp_sources="void rp_run(torch::Tensor w, torch::Tensor out, int64_t kind, int64_t A, int64_t B, int64_t C, int64_t ctas, int64_t nper, int64_t so);",
                    cuda_sources="#define SP_LIST(X) X(1, 0, 8)\n#define RP_TMA_LIST(X) " + " ".join(rpt) + "\n#define RP_LDG_LIST(X) " + " ".join(rpl) + "\n" + spsrc,
                    functions=["rp_run"], extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"], verbose=False)
if 'buildonly' in sys.argv: sys.exit(0)
dev = 'cuda'
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device=dev)
WB = torch.zeros(64 << 20, dtype=torch.uint8, device=dev)
RO = torch.zeros(1 << 16, dtype=torch.int32, device=dev)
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
    w = W[layer].contiguous(); N, K = w.shape
    comp = sub.compress_bf16(w); S, KB = comp["S"], comp["KB"]
    rows, cols, hb, lb = (comp[k].cpu() for k in ("rows", "cols", "hb", "lb"))
    fns = []
    for c in FLC[layer]:
        NW, SPC, UPS, R, XM, ESR, SO, OB = c[:8]
        st_ = fl_stream(comp, NW, SPC, UPS, ESR, SO, c[9] if len(c) > 9 else 0).to(dev)
        fns.append((f"fl{c}", lambda x, out, st_=st_, cfg=fl_cfg(*c), b=comp["base"]: flext.fl_run(st_, x, out, b, cfg)))
    MT, ST, WK, CS, code = RDP[layer]; KU = KB // CS // WK
    ur = comp["units"].view(S, 1, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous().to(dev)
    er = sub.plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, 1).to(dev)
    fns.append((f"rd{RDP[layer]}", lambda x, out, KB=KB, b=comp["base"], p=RDP[layer]: rdext.rd_run(ur, x, out, er, KB, b, p[0], p[1], p[2], p[3], 1, p[4])))
    for r in RINGS[layer]:
        nb = r[4] * r[5] * (r[1] if r[0] == 0 else r[2] * 512)
        fns.append((f"ring{'tma' if r[0] == 0 else 'ldg'}{r[1:]} {nb / 1e6:.1f}MB", lambda x, out, r=r: rpext.rp_run(WB, RO, r[0], r[1], r[2], r[3], r[4], r[5], r[6])))
    for m in MS:
        x = torch.randn((m, K), device=dev).to(torch.bfloat16)
        gs, keep = [], []
        for name, fn in fns:
            out = torch.empty((m, N), dtype=torch.bfloat16, device=dev); keep.append(out)
            gs.append(graph(lambda fn=fn, out=out: fn(x, out)))
        allg = gs + [gfix]
        tg(allg, 5)
        res = [tg(allg, reps) for _ in range(rounds)]
        for i, (n_, _) in enumerate(fns):
            if m != MS[0] and n_.startswith("ring"): continue
            v = sorted(r[i] - r[-1] for r in res)
            print(f"{layer} m={m}: {statistics.median(v):6.2f} us [{v[0]:.2f}..{v[-1]:.2f}]  {n_}", flush=True)
