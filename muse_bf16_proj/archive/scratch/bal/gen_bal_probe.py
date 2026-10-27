# Generate probe/sw_bal1.py: H200 check-run probe for the qkv balance premise. kernel_fn is plain torch; prepare()
# times the rd qkv m=1 / m=8 picks (VE) and their escape-free diagnostics on the real qkv (2304 x 8192: 144 CTAs, 12 SMs
# hold two) against a synthetic 2048 x 9216 matrix (the same bytes on 128 CTAs, one per SM, 9 units per warp) and a
# 2048 x 8192 one (128 CTAs, 11% fewer bytes), judge-style (graph of one launch, cold L2, alternating order, minus a
# trivial graph), and re-prints its [BAL] lines at exit.
# usage: python3 scratch/bal/gen_bal_probe.py
import ast, os
ROOT = '/home/ubuntu/okc-work/muse_bf16_proj/'
sub = open(ROOT + 'sub_v91.py').read()
tree = ast.parse(sub)
want = ["_d9", "compress_bf16", "decode_units", "plan_rd_ve"]
seg = {n.name: ast.get_source_segment(sub, n) for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in want}
assert set(seg) == set(want), set(want) - set(seg)
hdr = open(ROOT + 'scratch/agent_router3/probe_rtx.py').read()
hdr = hdr[:hdr.index('class Inputs(TypedDict):')] + 'class Inputs(TypedDict):\n    x: torch.Tensor\n    config: Config\n\n'
hdr = hdr.replace('probe_rtx (agent_router3): router m = 128 / 256 kernels (current picks rtc2 / rtw / rtws vs src/rtx.cu rtx)\ntimed on the judge GPU.',
                  'sw_bal1: qkv balance premise (144 CTAs with 12 doubled SMs vs 128 single CTAs, same bytes), rd qkv m=1 / 8 picks.')
CODES = [8388725, 8388725 | (1 << 27), 8388725 | (1 << 31), 8388725 | (1 << 33), 8389349, 8389349 | (1 << 27), 8389349 | (1 << 31), 8389349 | (1 << 33)]
B35 = 1 << 35
MINI = [8388725 - 4 + B35, 8388725 - 4 + B35 + (1 << 33), 8388725 - 4 + B35 + (1 << 31),
        8389349 - 4 + B35, 8389349 - 4 + B35 + (1 << 33), 8389349 - 4 + B35 + (1 << 31)]
M16 = [1 + 32 + (1 << 23) + B35, 1 + 2 + 1024 + 32 + 64 + (1 << 23) + B35]   # MINI at m=16 (MT=2, WK=16, S=1)
P16 = 50275 | (1 << 23)                                                        # current qkv m=16 pick (2,1,4,4)
xl = (" ".join(f"RDX(1, 1, 16, 1, {k}, {c})" for c in CODES for k in (8, 9)) + " " + " ".join(f"RDX(1, 1, 16, 1, 8, {c})" for c in MINI)
      + " " + " ".join(f"RDX(2, 1, 16, 1, 8, {c})" for c in M16) + f" RDX(2, 1, 4, 4, 8, {P16})")
rd = open(ROOT + 'src/rd.cu').read()
body = '''
import math
_OUT = []
atexit.register(lambda: print("\\n".join(["[BAL-END]"] + _OUT), flush=True))
def _p(line):
    _OUT.append(line)
    print(line, flush=True)
RD_SRC = %r
CODES = %r
MINI = %r
M16 = %r
P16 = %r


def _graph(fn):
    s = torch.cuda.Stream(); s.wait_stream(torch.cuda.current_stream())
    with torch.cuda.stream(s): fn(); fn()
    torch.cuda.current_stream().wait_stream(s); torch.cuda.synchronize()
    g = torch.cuda.CUDAGraph()
    with torch.cuda.graph(g): fn()
    torch.cuda.synchronize(); return g


def _probe(weights):
    t0 = time.time()
    dev = weights["qkv_gate"].device
    os.environ.setdefault("TORCH_CUDA_ARCH_LIST", "9.0a")
    ext = load_inline("bal1p", cpp_sources="void rd_run(torch::Tensor w, torch::Tensor x, torch::Tensor out, torch::Tensor esc, int64_t KB, int64_t base, int64_t MT, int64_t ST, int64_t WK, int64_t CS, int64_t RT, int64_t D9);",
                      cuda_sources=RD_SRC, functions=["rd_run"],
                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-DRD_NO_LEGACY", "-DD9_LAYOUT", "-DRD_ER4", "-DRD_ESR=16"], verbose=False)
    _p(f"[BAL] {torch.cuda.get_device_name()} compiled {time.time() - t0:.0f}s")
    FL = torch.empty(64 << 20, dtype=torch.float32, device=dev).fill_(1.0)
    def tg(gs, reps):
        ev = [[] for _ in gs]
        for r in range(reps):
            for i in (range(len(gs)) if r %% 2 == 0 else reversed(range(len(gs)))):
                FL.sum(); a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gs[i].replay(); b.record(); ev[i].append((a, b))
        torch.cuda.synchronize()
        return [statistics.median(a.elapsed_time(b) * 1e3 for a, b in e) for e in ev]
    z = torch.zeros(1, device=dev); gfix = _graph(lambda: z.add_(1))
    g = torch.Generator(device=dev).manual_seed(11)
    mats = {"qkv 2304x8192 (144 CTAs)": weights["qkv_gate"],
            "syn 2048x9216 (128 CTAs, same bytes)": (torch.randn((2048, 9216), generator=g, device=dev) / math.sqrt(9216)).to(torch.bfloat16),
            "syn 2048x8192 (128 CTAs, -11%% bytes)": (torch.randn((2048, 8192), generator=g, device=dev) / math.sqrt(8192)).to(torch.bfloat16)}
    gs, names, keep = [], [], []
    for name, w in mats.items():
        comp = compress_bf16(w.contiguous())
        S, KB = comp["S"], comp["KB"]
        WK, CS = 16, 1
        KU = KB // WK
        units = comp["units"].view(S, 1, CS, WK, KU, 1536).permute(4, 0, 2, 3, 1, 5).reshape(KU, S * CS * WK, 1536).contiguous().to(dev)
        esc = plan_rd_ve(S, KB, WK, CS, comp["rows"].cpu(), comp["cols"].cpu(), comp["hb"].cpu(), comp["lb"].cpu()).to(dev)
        rec_ = esc.contiguous().view(torch.uint8).view(units.shape[1], 64)
        uvei = torch.cat([torch.cat([units[0], rec_], dim=1).flatten(), units[1:].flatten()]).contiguous()   # VEI stream
        for m in (1, 8):
            x = torch.randn((m, w.shape[1]), generator=g, device=dev).to(torch.bfloat16)
            refo = (x.double() @ w.double().t())
            for code in (CODES[:4] if m == 1 else CODES[4:]):
                out = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device=dev)
                vei = (code >> 33) & 1
                uu = uvei if vei else units
                fn = (lambda u=uu, x=x, out=out, e=esc, KB=KB, b=comp["base"] | ((64 << 8) if vei else 0), c=code: ext.rd_run(u, x, out, e, KB, b, 1, 1, 16, 1, 1, c))
                fn(); torch.cuda.synchronize()
                err = float((out.double() - refo).norm() / refo.norm())
                keep.append((units, uvei, x, out, esc))
                gs.append(_graph(fn)); names.append(f"{name} m={m} code {code}{' (escape-free diag)' if code >> 27 & 1 else ' RS' if code >> 31 & 1 else ' VEI' if code >> 33 & 1 else ' VE'} err {err:.1e}")
    # MINI (rd code bit 35): the real qkv as 128 CTAs x (16-row strip + 2 escape-free mini rows), same bytes
    w = weights["qkv_gate"]
    pk = pack_mini(w, compress_bf16)
    G, KB, WK = pk["G"], pk["KB"], 16
    c = pk["comp"]
    plan = plan_rd_ve(G, KB, WK, 1, c["rows"].cpu(), c["cols"].cpu(), c["hb"].cpu(), c["lb"].cpu())
    mesc = torch.cat([plan.flatten(), pk["perm"]]).contiguous().to(dev)
    mun = stream_mini(pk["units"], pk["words"], G, KB, WK).to(dev)
    mvei = stream_mini(pk["units"], pk["words"], G, KB, WK, rec=plan.contiguous().view(torch.uint8).view(G * WK, 64)).to(dev)
    for m in (1, 8):
        x = torch.randn((m, w.shape[1]), generator=g, device=dev).to(torch.bfloat16)
        refo = (x.double() @ w.double().t())
        for code in (MINI[:3] if m == 1 else MINI[3:]):
            out = torch.empty((m, w.shape[0]), dtype=torch.bfloat16, device=dev)
            vei = (code >> 33) & 1
            fn = (lambda u=(mvei if vei else mun), x=x, out=out, b=pk["base"] | ((64 << 8) if vei else 0), c=code: ext.rd_run(u, x, out, mesc, KB, b, 1, 1, 16, 1, 1, c))
            fn(); torch.cuda.synchronize()
            err = float((out.double() - refo).norm() / refo.norm())
            keep.append((mun, mvei, mesc, x, out))
            gs.append(_graph(fn)); names.append(f"MINI qkv (128 CTAs x 18 rows) m={m} code {code}{' RS' if code >> 31 & 1 else ' VEI' if code >> 33 & 1 else ' VE'} err {err:.1e}")
    # m=16: the current pick (2,1,4,4: cluster-4 K split, 576 CTAs) vs MINI with MT=2 (128 CTAs)
    cf = compress_bf16(w.contiguous())
    S0 = w.shape[0] // 16
    u16 = cf["units"].view(S0, 1, 4, 4, 8, 1536).permute(4, 0, 2, 3, 1, 5).reshape(8, S0 * 16, 1536).contiguous().to(dev)
    p16 = plan_rd_ve(S0, cf["KB"], 4, 4, cf["rows"].cpu(), cf["cols"].cpu(), cf["hb"].cpu(), cf["lb"].cpu()).to(dev)
    x16 = torch.randn((16, w.shape[1]), generator=g, device=dev).to(torch.bfloat16)
    ref16 = (x16.double() @ w.double().t())
    for code in [P16] + M16:
        out = torch.empty((16, w.shape[0]), dtype=torch.bfloat16, device=dev)
        if (code >> 35) & 1:
            fn = (lambda out=out, c=code: ext.rd_run(mun, x16, out, mesc, KB, pk["base"], 2, 1, 16, 1, 1, c))
        else:
            fn = (lambda out=out, c=code: ext.rd_run(u16, x16, out, p16, cf["KB"], cf["base"], 2, 1, 4, 4, 1, c))
        fn(); torch.cuda.synchronize()
        err = float((out.double() - ref16).norm() / ref16.norm())
        keep.append((u16, p16, x16, out))
        gs.append(_graph(fn)); names.append(f"{'MINI qkv (128 CTAs x 18 rows)' if code >> 35 & 1 else 'qkv pick (2,1,4,4) 576 CTAs'} m=16 code {code} err {err:.1e}")
    allg = gs + [gfix]
    tg(allg, 5)
    res = [tg(allg, 41) for _ in range(7)]
    for i, n_ in enumerate(names):
        v = sorted(r[i] - r[-1] for r in res)
        _p(f"[BAL] {statistics.median(v):6.2f} us [{v[0]:.2f}..{v[-1]:.2f}]  {n_}")
    _p(f"[BAL] done {time.time() - t0:.0f}s")


def prepare(weights: Weights):
    st = {k: v.contiguous() for k, v in weights.items() if k != "router"}
    r = weights["router"].contiguous()
    hi = r.to(torch.bfloat16)
    lo = (r - hi.float()).to(torch.bfloat16)
    st["router_hi_t"] = hi.t().contiguous()
    st["router_lo_t"] = lo.t().contiguous()
    try:
        _probe(weights)
    except Exception as e:
        _p(f"[BAL] probe failed: {str(e)[:300]}")
    torch.cuda.synchronize()
    return st


def kernel_fn(data: Inputs, st) -> torch.Tensor:
    x = data["x"]
    cfg = data["config"]
    layer, n = cfg["layer"], cfg["n"]
    if layer == "router":
        acc = torch.mm(x, st["router_hi_t"], out_dtype=torch.float32)
        acc += torch.mm(x, st["router_lo_t"], out_dtype=torch.float32)
        return acc
    return x @ st[layer][:n].T
''' % ("#define RD_XLIST " + xl + "\n" + rd, CODES, MINI, M16, P16)
mini_src = open(ROOT + 'scratch/bal/mini.py').read().split('import torch', 1)[1]
out = hdr + "\n\n" + "\n\n\n".join(seg[n] for n in want) + "\n" + mini_src + "\n" + body
open(ROOT + 'probe/sw_bal1.py', 'w').write(out)
print("wrote probe/sw_bal1.py", len(out))
