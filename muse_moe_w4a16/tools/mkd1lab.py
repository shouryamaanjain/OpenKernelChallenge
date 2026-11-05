"""Make a submission that runs D1K (dev/d1k.py) for bs 1 on top of a hybrid base (sub_v180f-style), optionally with
an H200 lab inside prepare(): paired graph-replay timing (cold L2 before every replay, fixed cost subtracted, fresh
judge-like routings) of D1K variants against the base's own bs-1 path, split by local expert count.
usage: python tools/mkd1lab.py base.py out.py [--lab] [--flags -DX,-DY] [--var tag=-DX,-DY ...] [--reps N]"""
import argparse, re, sys

sys.path.insert(0, "dev")
import d1k  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("base")
ap.add_argument("out")
ap.add_argument("--lab", action="store_true")
ap.add_argument("--flags", default="-DD1_ENDX=2,-DD1_ENDD=1")
ap.add_argument("--var", action="append", default=[])
ap.add_argument("--reps", type=int, default=240)
ap.add_argument("--trace", action="store_true", help="also a traced D1K run (stamps + per-unit cycle profile) in prepare")
a = ap.parse_args()

full = open(a.base).read()
flags = [f for f in a.flags.split(",") if f]
tag = re.sub(r"\W", "_", a.out.split("/")[-1].replace(".py", ""))
variants = [("d1k", flags)] + [(v.split("=", 1)[0], [f for f in v.split("=", 1)[1].split(",") if f]) for v in a.var]

block = '''

# ===================================================================================================================
# D1K: a dedicated kernel for one token (decode bs 1): dynamic unit queue, x[0] B fragments at entry, phase-1 B rows
# prefetched into shared memory per K half by an aux warp, last-arriver reductions, distributed combine.
# ===================================================================================================================
_D1K_CUDA = r"""''' + d1k.D1K_HDR + d1k.D1K_CUDA + '''"""
_D1K_CPP = r"""''' + d1k.D1K_CPP + '''"""
_D1K_FLAGS = ''' + repr(flags) + '''
_D1K_MODS = {}


def _d1k_module(flags=None):
    fl = tuple(_D1K_FLAGS if flags is None else flags)
    if fl not in _D1K_MODS:
        name = "''' + tag + '''_d1k" + "".join(re.sub(r"\\W", "_", f.replace("-D", "_")) for f in fl)
        _D1K_MODS[fl] = load_inline(name, cpp_sources=_D1K_CPP, cuda_sources=_D1K_CUDA, functions=["d1k_forward"],
                                    extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math",
                                                       "-lineinfo"] + list(fl), verbose=False)
    return _D1K_MODS[fl]


def _d1k_state(device):
    return {
        "inter": torch.full((2 * 8, 4096), -1, dtype=torch.int16, device=device).view(torch.bfloat16),
        "zbuf": torch.full((2 * 8, 4096), -1, dtype=torch.int16, device=device).view(torch.bfloat16),
        "ssp": torch.full((2 * 8 * 256,), -1, dtype=torch.int32, device=device).view(torch.float32),
        "ctrl": torch.zeros((64,), dtype=torch.int32, device=device),
        "trace": torch.zeros((132 * 32,), dtype=torch.int64, device=device),
    }


def _d1k_run(mod, data, own, d1, out):
    mod.d1k_forward(data["hidden_states"], data["topk_ids"], data["topk_weights"], data["config"]["local_start"],
                    own["w1"], own["w2"], own["gs1"], own["gs2"], own["postw"], d1["inter"], d1["zbuf"], out, d1["ctrl"],
                    d1["trace"], own["grid"], d1["ssp"])
    return out
'''

lab = '''
_D1K_LAB_VARIANTS = ''' + repr(variants) + '''
_D1K_LAB_REPS = ''' + str(a.reps) + '''


def _d1k_lab(state):
    import statistics, time
    own = state["own"]
    dev = own["w1"].device
    mods = {t: _d1k_module(f) for t, f in _D1K_LAB_VARIANTS}
    sts = {t: _d1k_state(dev) for t, _ in _D1K_LAB_VARIANTS}
    flush = torch.ones(64 << 22, dtype=torch.float32, device=dev)
    d0 = _jl_inputs(1, 1)
    sx, sid, stw = d0["hidden_states"].clone(), d0["topk_ids"].clone(), d0["topk_weights"].clone()
    sdata = {"hidden_states": sx, "topk_ids": sid, "topk_weights": stw, "config": d0["config"]}
    graphs = {}
    outs = {}
    for t, _ in _D1K_LAB_VARIANTS:
        outs[t] = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
        _d1k_run(mods[t], sdata, own, sts[t], outs[t])
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _d1k_run(mods[t], sdata, own, sts[t], outs[t])
        graphs[t] = g
    outs["base"] = _own_kernel_fn(sdata, own)
    torch.cuda.synchronize()
    gb = torch.cuda.CUDAGraph()
    with torch.cuda.graph(gb):
        outs["base"] = _own_kernel_fn(sdata, own)
    graphs["base"] = gb
    xz = torch.zeros(1, device=dev)
    ge = torch.cuda.CUDAGraph()
    with torch.cuda.graph(ge):
        xz.add_(1)
    fc = []
    for _ in range(100):
        flush.sum()
        e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        e0.record(); ge.replay(); e1.record()
        torch.cuda.synchronize()
        fc.append(e0.elapsed_time(e1) * 1e3)
    fcm = statistics.median(fc)
    tags = [t for t, _ in _D1K_LAB_VARIANTS] + ["base"]
    res = {t: {} for t in tags}
    bad = 0
    t_start = time.time()
    for i in range(_D1K_LAB_REPS):
        if time.time() - t_start > 90:
            break
        d = _jl_inputs(1, 50000 + i)
        sx.copy_(d["hidden_states"]); sid.copy_(d["topk_ids"]); stw.copy_(d["topk_weights"])
        ids = d["topk_ids"].flatten()
        E = int(((ids >= 0) & (ids < 32)).sum())
        order = tags[i % len(tags):] + tags[:i % len(tags)]
        for t in order:
            flush.sum()
            e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            e0.record(); graphs[t].replay(); e1.record()
            torch.cuda.synchronize()
            res[t].setdefault(E, []).append(e0.elapsed_time(e1) * 1e3 - fcm)
        if i % 16 == 0:
            ref = outs["base"].float()
            for t, _ in _D1K_LAB_VARIANTS:
                err = ((outs[t].float() - ref).norm() / ref.norm().clamp(min=1e-12)).item()
                if not err < 2e-2:
                    bad += 1
    lines = [f"d1lab fixed {fcm:.2f} us, reps {i + 1}, mismatches vs base {bad}"]
    for E in sorted(res["base"]):
        b = statistics.median(res["base"][E])
        parts = [f"base {b:6.2f}"]
        for t, _ in _D1K_LAB_VARIANTS:
            v = statistics.median(res[t][E])
            pr = [res["base"][E][j] / res[t][E][j] for j in range(len(res[t][E]))]
            parts.append(f"{t} {v:6.2f} (x{statistics.median(pr):.3f})")
        lines.append(f"d1lab E={E} n {len(res['base'][E]):3d}: " + " | ".join(parts))
    for t, _ in _D1K_LAB_VARIANTS:
        allp = [res["base"][E][j] / res[t][E][j] for E in res[t] for j in range(len(res[t][E]))]
        lines.append(f"d1lab {t}: median paired ratio base/{t} over all reps {statistics.median(allp):.4f}")
    for ln in lines:
        print(ln, flush=True)
    return lines
'''

trlab = '''


def _d1k_trace_lab(state):
    """D1K on the judge GPU, traced (-DD1_TRACE: per-CTA stamps) and profiled (+ -DD1_PROF: per-unit cycles of the
    first 4 consumer warps), one cold-L2 graph replay per routing, routings with 2 and 3 local experts."""
    import statistics
    own = state["own"]
    dev = own["w1"].device
    lines = []
    flush = torch.ones(64 << 22, dtype=torch.float32, device=dev)
    names = {0: "entry", 1: "tma0", 2: "data0", 8: "ph1u", 9: "ph1B", 6: "Bwait", 3: "done", 13: "red", 7: "comb"}
    for tag, extra in (("tr", ["-DD1_TRACE"]), ("prof", ["-DD1_TRACE", "-DD1_PROF"])):
        fl = list(_D1K_FLAGS) + extra
        mod = _d1k_module(fl)
        st = _d1k_state(dev)
        G = own["grid"]
        for want in (2, 3):
            got = 0
            for i in range(400):
                d = _jl_inputs(1, 70000 + i)
                ids = d["topk_ids"].flatten()
                if int(((ids >= 0) & (ids < 32)).sum()) != want:
                    continue
                out = torch.empty((1, 4096), dtype=torch.bfloat16, device=dev)
                _d1k_run(mod, d, own, st, out)  # warm (code in place), then the cold-L2 replay below
                torch.cuda.synchronize()
                st["trace"].zero_()
                flush.sum()
                torch.cuda.synchronize()
                _d1k_run(mod, d, own, st, out)
                torch.cuda.synchronize()
                t = st["trace"].view(-1, 32).cpu()
                t0 = int(t[:G, 0][t[:G, 0] > 0].min())
                if tag == "tr":
                    parts = []
                    for k, nm in names.items():
                        v = t[:G, k]
                        v = v[v > 0]
                        if len(v):
                            us = (v - t0).float() / 1000.0
                            parts.append(f"{nm} {us.min():.2f}/{us.median():.2f}/{us.max():.2f}")
                    lines.append(f"d1tr E={want} #{got}: " + " | ".join(parts))
                    lt = t[:G, 16:32]
                    lt = ((lt[lt > 0] - t0).float() / 1000.0)
                    nb = int(lt.max().item()) + 1
                    hist = torch.histc(lt, bins=nb, min=0, max=nb)
                    lines.append(f"d1tr E={want} #{got} unit starts per us (x36KB, TB/s): " + " ".join(f"{h * 36864 / 1e6:.2f}" for h in hist.tolist()))
                else:
                    for w in range(4):
                        pr = t[:G, 16 + 4 * w: 20 + 4 * w].clone()
                        nn = (pr[:, 3] >> 40).float().clamp(min=1)
                        pbt = (pr[:, 3] & ((1 << 40) - 1)).float()
                        lines.append(f"d1tr prof E={want} #{got} warp {w}: cycles/unit wait {(pr[:, 0].float() / nn).median():.0f} B {(pbt / nn).median():.0f} mma {(pr[:, 1].float() / nn).median():.0f} post {(pr[:, 2].float() / nn).median():.0f} (units/CTA {nn.median():.1f})")
                    v = t[:G, 7]
                    v = v[v > 0]
                    if len(v):
                        lines.append(f"d1tr prof E={want} #{got}: comb end med {((v - t0).float() / 1000.0).median():.2f} us")
                got += 1
                if got >= 2:
                    break
    for ln in lines:
        print(ln, flush=True)
    return lines
'''

# prepare: add the D1K state (and the lab); kernel_fn: bs 1 -> D1K
old_prep = '''    th.join()
    return {"own": own, "ext": _X_prepare(weights)}


def kernel_fn(data, state):
    M = data["hidden_states"].shape[0]
    if M <= _HYB_THRESH or (_HYB_HI and M > _HYB_HI):
        return _own_kernel_fn(data, state["own"])
    return _X_kernel_fn(data, state["ext"])
'''
assert old_prep in full, "base prepare/kernel_fn pattern not found"
new_prep = '''    th.join()
    st = {"own": own, "ext": _X_prepare(weights)}
    _d1k_module()
    st["d1k"] = _d1k_state(own["w1"].device)
''' + ('''    try:
        st["d1lab"] = _d1k_lab(st)
    except Exception as ex:  # diagnostics only
        print("d1lab failed:", repr(ex)[:400], flush=True)
''' if a.lab else '') + ('''    try:
        st["d1tr"] = _d1k_trace_lab(st)
    except Exception as ex:  # diagnostics only
        print("d1tr failed:", repr(ex)[:400], flush=True)
''' if a.trace else '') + '''    torch.cuda.synchronize()
    return st


def kernel_fn(data, state):
    M = data["hidden_states"].shape[0]
    if M == 1 and data["config"]["local_count"] == LOCAL:
        out = torch.empty((1, 4096), dtype=torch.bfloat16, device=data["hidden_states"].device)
        return _d1k_run(_d1k_module(), {"hidden_states": data["hidden_states"].contiguous(),
                                         "topk_ids": data["topk_ids"].contiguous(),
                                         "topk_weights": data["topk_weights"].contiguous(),
                                         "config": data["config"]}, state["own"], state["d1k"], out)
    if M <= _HYB_THRESH or (_HYB_HI and M > _HYB_HI):
        return _own_kernel_fn(data, state["own"])
    return _X_kernel_fn(data, state["ext"])
'''
full = full.replace(old_prep, new_prep)
# the D1K block (and lab) go right before the hybrid prepare
k = full.index("def prepare(weights):\n    # the external MAIN build compiles")
jl = ""
if (a.lab or a.trace) and "_jl_inputs" not in full:
    jl = '''

def _jl_inputs(bs, seed, device="cuda"):
    gen = torch.Generator(device=device).manual_seed(seed)
    x = torch.randn((bs, 4096), generator=gen, device=device).to(torch.bfloat16)
    scores = torch.rand((bs, 256), generator=gen, device=device)
    z = torch.randn((256,), generator=gen, device=device)
    u = torch.rand((256,), generator=gen, device=device).clamp(min=1e-12)
    scores = scores + 0.03 * z / (-u.log()).sqrt()
    routed = scores.topk(8, dim=-1)
    ids = routed.indices
    pairs = torch.bincount((ids // 32).flatten(), minlength=8)
    ids = (ids - 32 * pairs.argmax()) % 256
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float(),
            "config": {"local_start": 0, "local_count": 32}}
'''
full = full[:k] + block + (lab if a.lab else "") + (jl if (a.lab or a.trace) else "") + (trlab if a.trace else "") + "\n\n" + full[k:]
open(a.out, "w").write(full)
print("wrote", a.out, "variants", variants if a.lab else flags)
