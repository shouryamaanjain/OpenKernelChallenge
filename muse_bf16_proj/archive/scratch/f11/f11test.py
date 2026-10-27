# rd 12-bit vs rd F11 (11-bit units, code bit 21): exactness (probe rows at escape columns) + cold-L2 graph timing.
# usage: f11test.py layer:m:MT,ST,WK,CS,CODE ...   (each config runs as 12-bit and as F11 = CODE | 1 << 21)
import os, sys, statistics, torch, importlib.util, fcntl
sys.path.insert(0, '/work/muse_bf16_proj'); sys.path.insert(0, '/work/muse_bf16_proj/scratch/f11')
import reference as ref
from f11 import compress11, compress11_full, plan_rd11, plan_rd11d, rd11_stream, rd11_stream_rec, eh_units, fx_stream, plan_rd_ve
from torch.utils.cpp_extension import load_inline
spec = importlib.util.spec_from_file_location('sub', '/work/muse_bf16_proj/sub_v72.py'); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
KBS = {"qkv_gate": 128, "pooler": 128, "o": 16, "unpooler": 64}
F = 1 << 21
KINDS = os.environ.get("F11KINDS", "12,11").split(",")
KC = {"12": 0, "11": F, "11nr": F | (1 << 22), "11np": F | (2 << 22), "11ns": F | (3 << 22),
      "12ne": 1 << 27, "11d": F | (1 << 28), "11r": F | (1 << 29), "11rnp": F | (1 << 29) | (2 << 22), "11rns": F | (1 << 29) | (3 << 22), "12h": 1 << 30, "11s": F | (1 << 30), "12d": 1 << 28, "12x": 1 << 22, "12v": 1 << 23, "12vi": (1 << 23) | (1 << 22), "12nw": (1 << 27) | (1 << 23), "11npj": F | (2 << 22), "11npc": F | (2 << 22), "11j": F}   # j: records prepended to the unit buffer; c: counts only (rs 16)
cfgs = []
for a in sys.argv[1:]:
    layer, m, c = a.split(':')
    cfgs.append((layer, int(m), [int(v) for v in c.split(',')]))
xl = []
for layer, m, c in cfgs:
    MT, ST, WK, CS, D9 = c
    KB = KBS[layer]
    kuc = KB // (CS * WK) if (D9 >> 5) & 1 else 0
    for code in [D9 | KC[k] for k in KINDS]:
        t = f"RDX({MT}, {ST}, {WK}, {CS}, {kuc}, {code})"
        if t not in xl: xl.append(t)
HDR = "#define RD_XLIST " + " ".join(xl) + "\n"
TL = bool(os.environ.get("F11TL"))
CPP = "void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);" + ("\ntorch::Tensor rd_tl_get(int64_t n);" if TL else "")
src = HDR + open('/work/muse_bf16_proj/src/rd.cu').read()
ext = load_inline(os.environ.get("F11NAME", "f11test1"), cpp_sources=CPP, cuda_sources=src, functions=["rd_run"] + (["rd_tl_get"] if TL else []),
                  extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_ER4", "-DRD_ESR=16", "-DD9_LAYOUT", "-DRD_NO_LEGACY", "-Xptxas=-v" if os.environ.get("PTXV") else "-O3"] + (["-DRD_TL"] if TL else []), verbose=False)
W = ref.generate_weights(ref.WEIGHTS_SEED)
FL = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
def graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g
def tg(gs, reps=31):
    ev = [[] for _ in gs]
    for r in range(reps):
        for i in (range(len(gs)) if r % 2 == 0 else reversed(range(len(gs)))):
            FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
    torch.cuda.synchronize()
    return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
z = torch.zeros(1, device='cuda'); gfix = graph(lambda: z.add_(1))
keep, cache, groups = [], {}, {}
for layer, m, c in cfgs:
    w = W[layer]
    if layer == "unpooler" and m <= 8: w = w[:1024]
    n, k = w.shape
    if (layer, n) not in cache: cache[(layer, n)] = (sub.compress_bf16(w.contiguous()), compress11_full(w.contiguous()))
    comp, c11 = cache[(layer, n)]
    S, KB = n // 16, comp["KB"]
    rows, cols, hb, lb = comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()
    x = ref.generate_input(m, layer, seed=7)["x"].clone()
    ecols = (comp["cols"][torch.randperm(comp["cols"].numel())[:m]] if os.environ.get("E12") else c11["cols"][torch.randperm(c11["cols"].numel())[:m]]).tolist()
    for i, cc in enumerate(ecols[:m]):
        if i % 2 == 0: x[i] = 0; x[i, cc] = 4.0     # probe rows at F11 escape columns: outputs must equal the column exactly
    refo = x.double() @ w.double().t()
    prow = ((x != 0).sum(1) == 1).nonzero().flatten()
    MT, ST, WK, CS, D9 = c; WR = 1 << ((D9 >> 11) & 3)
    KU = KB // CS // WK
    ust = comp["units"][:S].view(S // WR, WR, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous()
    pr = sub.plan_rd(S, KB, WK, CS, rows, cols, hb, lb, WR)[:, :, 0]
    assert bool((pr[:, 16:] == -1).all()), "more than 16 escape records in a warp"
    esc = pr[:, :16].contiguous().cuda()
    vesc = plan_rd_ve(S, KB, WK, CS, rows, cols, hb, lb, WR).cuda()
    uvei = torch.cat([torch.cat([ust[0], vesc.view(torch.uint8).view(-1, 64)], 1).flatten(), ust[1:].flatten()])   # VEI: unit 0 + 16 record words
    u11 = rd11_stream(c11["units"], S, KB, WK, CS, WR)
    if "11s" in KINDS:
        if (layer, n, "s") not in cache: cache[(layer, n, "s")] = compress11(w.contiguous(), shift=True)
        c11s = cache[(layer, n, "s")]
        u11s = rd11_stream(c11s["units"], S, KB, WK, CS, WR)
        blks, rss = plan_rd11(S, KB, WK, CS, WR, c11s["rows"], c11s["cols"], c11s["e7"], c11s["base"])
        blks = blks.cuda()
        keep.extend([u11s, blks])
    blk, rs = plan_rd11(S, KB, WK, CS, WR, c11["rows"], c11["cols"], c11["e7"], c11["base"])
    blk = blk.cuda()
    joint = torch.cat([blk.flatten(), u11.flatten()])           # one allocation: record blocks, then the units
    jblk, ju11 = joint[:blk.numel()], joint[blk.numel():].view(u11.shape)
    cblk = blk[:, :16].contiguous()
    dblk, drs = plan_rd11d(S, KB, WK, CS, WR, c11)
    dblk = dblk.cuda()
    u11r = rd11_stream_rec(c11["units"], S, KB, WK, CS, WR, blk)
    # ED: the 12-bit escapes as deferred records (same block format as F11D, offset-0 decode = base)
    c12d = dict(rows=rows, cols=cols, e7=(hb & 0x7F).long(), base=comp["base"], sign=(hb >> 7).long(), lb=lb.long())
    eblk, ers = plan_rd11d(S, KB, WK, CS, WR, c12d)
    eblk = eblk.cuda()
    ufx, hsx = fx_stream(comp, ust, S, KB, WK, CS, WR)
    ufx = ufx.cuda()
    ueh = eh_units(sub, comp)[:S].view(S // WR, WR, CS, WK, KU, 1552).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1552).contiguous().cuda()
    for kind in KINDS:
        o = torch.empty((m, n), dtype=torch.bfloat16, device='cuda'); keep += [o, esc, ust, x, u11, blk, joint, cblk, dblk, u11r, ueh, eblk, ufx, vesc, uvei]
        if kind.startswith("12"):
            uu_ = ueh if kind == "12h" else ufx if kind == "12x" else uvei if kind == "12vi" else ust
            ee_, bb_ = (eblk, comp["base"] | (ers << 8)) if kind == "12d" else (esc, comp["base"] | (hsx << 8)) if kind == "12x" else (vesc, comp["base"]) if kind == "12v" else (vesc, comp["base"] | (64 << 8)) if kind == "12vi" else (esc, comp["base"])
            f = lambda o=o, esc=ee_, ust=uu_, x=x, c=c, kc=KC[kind], bb_=bb_: ext.rd_run(ust, x, o, esc, KB, bb_, c[0], c[1], c[2], c[3], 1, c[4] | kc)
        else:
            if kind == "11s":
                f = lambda o=o, blk=blks, u11=u11s, x=x, c=c, rs=rss, kc=KC[kind], b_=c11s["base"]: ext.rd_run(u11, x, o, blk, KB, b_ | (rs << 8), c[0], c[1], c[2], c[3], 1, c[4] | kc)
                try:
                    f(); torch.cuda.synchronize()
                except RuntimeError as e_:
                    print("skip", layer, m, kind, c, str(e_)[:200]); continue
                err = float((o.double() - refo).norm() / refo.norm())
                exact = bool(torch.equal(o[prow], refo[prow].to(torch.bfloat16))) if len(prow) else True
                groups.setdefault((layer, m), []).append((f"{kind}{tuple(c)} err={err:.1e} exact={exact}", graph(f)))
                continue
            bb, uu, rr = (jblk, ju11, rs) if kind.endswith("j") else (cblk, u11, 16) if kind.endswith("c") else (dblk, u11, drs) if kind == "11d" else (blk, u11r, rs) if kind.startswith("11r") else (blk, u11, rs)
            f = lambda o=o, blk=bb, u11=uu, x=x, c=c, rs=rr, kc=KC[kind]: ext.rd_run(u11, x, o, blk, KB, c11["base"] | (rs << 8), c[0], c[1], c[2], c[3], 1, c[4] | kc)
        try:
            f(); torch.cuda.synchronize()
        except RuntimeError as e_:
            print("skip", layer, m, kind, c, str(e_)[:200]); continue
        err = float((o.double() - refo).norm() / refo.norm())
        exact = bool(torch.equal(o[prow], refo[prow].to(torch.bfloat16))) if len(prow) else True
        if TL:
            G = (S // WR) * CS
            runs = []
            with open('/work/.gpu.lock', 'w') as lk:
                fcntl.flock(lk, fcntl.LOCK_EX)
                for rep in range(9):
                    FL.sum(); torch.cuda.synchronize(); f(); torch.cuda.synchronize()
                    t = ext.rd_tl_get(G).view(G, 8).double()
                    runs.append((t[:, :5] - t[:, 0].min()) / 1e3)
            d = torch.stack(runs).median(dim=0).values
            q = lambda k: f"{float(d[:, k].median()):5.2f}/{float(d[:, k].max()):5.2f}"
            print(f"TL {layer} m={m} {kind}{tuple(c)}: start {q(0)} | first-group {q(1)} | loop-end {q(2)} | red {q(3)} | end {q(4)}  (median/max over {G} CTAs, us)", flush=True)
            continue
        groups.setdefault((layer, m), []).append((f"{kind}{tuple(c)} err={err:.1e} exact={exact}", graph(f)))
with open('/work/.gpu.lock', 'w') as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    for (layer, m), items in groups.items():
        gs = [g for _, g in items]
        res = [tg(gs + [gfix]) for _ in range(3)]
        tf = statistics.median(r[-1] for r in res)
        print(f"{layer} m={m}: " + " | ".join(f"{nm} {statistics.median(r[i] for r in res) - tf:.2f}" for i, (nm, _) in enumerate(items)), flush=True)
