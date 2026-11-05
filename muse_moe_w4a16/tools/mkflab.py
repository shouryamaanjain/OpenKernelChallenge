"""Build an H200 lab for the fused small-batch kernel: base submission (judged, passes the tests) + fused1.py's module,
timed in prepare() graph-to-graph with a cold L2 against the base on bs <= 8 shapes (uniform and bandwidth-weighted
SM splits), plus per-SM bandwidth calibration and a traced timeline.
usage: python tools/mkflab.py base.py fused.py out.py"""
import sys, re
base, fpath, out = sys.argv[1], sys.argv[2], sys.argv[3]
s = open(base).read()
f = open(fpath).read()
name = re.sub(r'\W', '_', out.split('/')[-1].replace('.py', ''))
# the fused module's source block (everything from FUSED_SRC up to the end), with unique extension names
fstart = f.index('FUSED_SRC = r"""')
fsrc = f[fstart:]
fsrc = fsrc.replace('"muse_moe_fused1"', f'"{name}_fused"')
lab = r'''

# ---------------- fused small-batch kernel lab (diagnostics only, inside prepare) ----------------
''' + fsrc + r'''

_FDIAG = {
    "d1x2": (1, [1, 1]),
    "d1x3": (1, [1, 1, 1]),
    "d1x4": (1, [1, 1, 1, 1]),
    "bs4": (4, [2, 2, 1, 1, 1, 1, 1, 1, 1, 1, 1]),
    "v1a": (8, [3, 2, 2, 1, 1, 1, 1, 1, 1]),
    "v1b": (8, [5, 2, 2, 2, 1, 1, 1, 1, 1, 1, 1]),
}


def _fdiag_inputs(bs, counts):
    ids = torch.full((bs, 8), -1, dtype=torch.int64)
    fill = [0] * bs
    start = 0
    for e, c in enumerate(counts):
        for i in range(c):
            t = (start + i) % bs
            ids[t, fill[t]] = 3 * e % 32 if len(counts) < 11 else e
            fill[t] += 1
        start += c
    for t in range(bs):
        nxt = 32 + (t * 7) % 200
        while fill[t] < 8:
            ids[t, fill[t]] = nxt
            fill[t] += 1
            nxt += 1
    g = torch.Generator().manual_seed(1)
    x = torch.randn((bs, 4096), generator=g).to(torch.bfloat16)
    w = torch.rand((bs, 8), generator=g)
    w = w / w.sum(-1, keepdim=True)
    return {"hidden_states": x.cuda(), "topk_ids": ids.to(torch.int32).cuda(), "topk_weights": w.float().cuda(),
            "config": {"local_start": 0, "local_count": 32}}


def _flab(state, weights):
    import time, statistics, threading
    global FEXTRA, _fext
    t0 = time.time()
    # traced build in a thread while the plain one compiles here
    tr_box = {}
    def build_tr():
        try:
            tr_box["m"] = load_inline("@NAME@_fusedtr", cpp_sources=FUSED_CPP + "torch::Tensor get_ftrace();",
                                      cuda_sources=FUSED_SRC + FTRACE_CU, functions=["fused_forward", "sm_calib", "get_ftrace"],
                                      extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-DFTRACE"],
                                      verbose=False)
        except Exception as ex:
            tr_box["m"] = ex
    th = threading.Thread(target=build_tr)
    th.start()
    m = fmodule()
    dev = "cuda"
    w2f = torch.empty((32, 32, 256, 8, 144), dtype=torch.uint8, device=dev)
    for e in range(32):
        w2f[e] = repack_w2f(weights["w2"][e], weights["w2_sf"][e], _e5m3, _place)
    y = torch.zeros((32 * 8 * 4096,), dtype=torch.float32, device=dev)
    tcnt = torch.zeros((8,), dtype=torch.int32, device=dev)
    th.join()
    print(f"flab: builds + repack {time.time() - t0:.0f}s (traced build: {'ok' if not isinstance(tr_box.get('m'), Exception) else repr(tr_box.get('m'))[:300]})", flush=True)
    # per-SM bandwidth (H200)
    for per_kb in (1152, 4608):
        split_w, wsm = sm_split(dev, reps=6, per_kb=per_kb)
        ws = sorted(x for x in wsm if x > 0)
        nfast = sum(1 for x in ws if x > 1.1 * ws[len(ws) // 2])
        print(f"flab: per-SM GB/s ({per_kb} KB each): min {ws[0]:.1f} med {ws[len(ws)//2]:.1f} max {ws[-1]:.1f} | fast SMs (>1.1x median) {nfast}: "
              + " ".join(f"{i}:{x:.1f}" for i, x in enumerate(wsm) if x > 1.1 * ws[len(ws) // 2]), flush=True)
    nsm = len(wsm)
    split_u = torch.tensor([int(round(i / nsm * (1 << 20))) for i in range(nsm)] + [1 << 20], dtype=torch.int32, device=dev)
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)

    def fcall(mod, data, split):
        x = data["hidden_states"]
        o = torch.empty((x.shape[0], 4096), dtype=torch.bfloat16, device=dev)
        mod.fused_forward(x, data["topk_ids"], data["topk_weights"], 0, state["w1"], w2f, state["gs1"], state["gs2"],
                          state["postw"], y, tcnt, split, o, state["grid"])
        return o

    def bcall(data):
        return kernel_fn(data, state)

    summary = []
    for nm, (bs, counts) in _FDIAG.items():
        d = _fdiag_inputs(bs, counts)
        variants = [("v71", lambda: bcall(d)), ("fu", lambda: fcall(m, d, split_u)), ("fw", lambda: fcall(m, d, split_w))]
        graphs, ref = {}, None
        for tag, fn in variants:
            for _ in range(2):
                o = fn()
            torch.cuda.synchronize()
            if ref is None:
                ref = o.float()
            err = float((o.float() - ref).norm() / ref.norm().clamp(min=1e-12))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            graphs[tag] = (g, err)
        times = {t: [] for t in graphs}
        tags = list(graphs)
        for rep in range(40):
            for t in (tags if rep % 2 == 0 else tags[::-1]):
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); graphs[t][0].replay(); b.record()
                times[t].append((a, b))
        torch.cuda.synchronize()
        med = {t: statistics.median(a.elapsed_time(b) * 1e3 for a, b in v) for t, v in times.items()}
        line = f"flab {nm:5s}: " + " | ".join(f"{t} {med[t]:7.1f}" + f" (err {graphs[t][1]:.1e})" for t in tags)
        summary.append(line)
        print(line, flush=True)
        del graphs
        # y and the token counters must be clean after every call
        if not bool((y == 0).all()) or not bool((tcnt == 0).all()):
            print(f"flab {nm}: y/tcnt NOT CLEAN", flush=True)
    mt = tr_box.get("m")
    if mt is not None and not isinstance(mt, Exception):
        names = {1: "setup", 2: "data0", 3: "w2start", 5: "consdone", 6: "fenced", 7: "end", 10: "cmb0", 13: "cmbloads", 11: "cmb1"}
        for nm in ("d1x3", "v1a"):
            bs, counts = _FDIAG[nm]
            d = _fdiag_inputs(bs, counts)
            for split, stag in ((split_u, "u"), (split_w, "w")):
                for _ in range(2):
                    fcall(mt, d, split)
                torch.cuda.synchronize()
                flush.sum()
                torch.cuda.synchronize()
                fcall(mt, d, split)
                torch.cuda.synchronize()
                tr = mt.get_ftrace().view(132, 32).double()
                rel = (tr - tr[:, 0].min()) / 1000.0
                line = f"ftl {nm:5s} {stag}:"
                for k, kn in names.items():
                    col = rel[:, k]
                    col = col[(col > 0) & (col < 1000)]
                    line += f" {kn} {col.min():.1f}/{col.median():.1f}/{col.max():.1f}" if len(col) else f" {kn} -"
                print(line, flush=True)
    for line in summary:
        print(line.replace("flab ", "fsum ", 1), flush=True)
'''
lab = lab.replace("@NAME@", name)
assert s.count('def kernel_fn(') == 1
s = s.replace('def kernel_fn(', lab + '\n\ndef kernel_fn(')
# hook: the last "    return state" of prepare()
pi = s.index('def prepare(')
ri = s.index('    return state\n', pi)
s = s[:ri] + """    try:
        _flab(state, weights)
    except Exception as ex:  # diagnostics only
        import traceback
        print("flab failed:", repr(ex)[:400], traceback.format_exc()[-1500:], flush=True)
""" + s[ri:]
open(out, 'w').write(s)
print('wrote', out, len(s), 'bytes')
