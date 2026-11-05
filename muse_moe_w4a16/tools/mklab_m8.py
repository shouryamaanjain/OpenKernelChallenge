"""Append an H200 A/B of fused small-batch kernels (the decode-layer session's moe8 + moe8c, and our F1 fork with the
combine inside) against the lab base, T <= 32 shapes, to a lab file made by mklab.py.
usage: python tools/mklab_m8.py lab.py      env M8V: comma list of variant tags (default m8w16d25,f1c)
  m8, m8d25, m8w16, m8w16d25: moe8 (8 / 16 consumer warps, dynamic tail 0 / 25%) + moe8c
  f1c, f1cz: F1 (16 warps, dyn 25) with the in-kernel combine; f1cz adds register accumulation of W2 partials"""
import sys, re, inspect, importlib.util, os
lab = sys.argv[1]
def load(path, name):
    sp = importlib.util.spec_from_file_location(name, path); m = importlib.util.module_from_spec(sp); sp.loader.exec_module(m); return m
m8 = load(os.environ.get('M8SRC', '/work/muse_moe_w4a16/tools/moe8_src_snap.py'), 'm8src')
f1 = load(os.environ.get('F1SRC', '/work/muse_moe_w4a16/tools/f1_src.py'), 'f1src')
W16 = ("-DM8_NCW=16", "-DM8_NSLOT=3", "-DM8_NOFUSED")
ALL = {"m8": ("m8", (), 0), "m8d25": ("m8", (), 25), "m8w16": ("m8", W16, 0), "m8w16d25": ("m8", W16, 25),
       "f1c": ("f1", W16 + ("-DF1_COMBINE",), 25), "f1cz": ("f1", W16 + ("-DF1_COMBINE", "-DF1_ZACC"), 25)}
sel = [t for t in os.environ.get('M8V', 'm8w16d25,f1c').split(',') if t]
variants = [(t,) + ALL[t] for t in sel]
s = open(lab).read()
lab_name = re.search(r'load_inline\("(\w+)_" \+ tag', s).group(1)
w2q_src = inspect.getsource(m8.w2_quads).replace('def w2_quads(', 'def _m8_w2q(').replace('__import__("torch")', 'torch')
code = '''
# ---------------- lab: fused small-batch kernels (moe8 + moe8c, F1 with the combine inside), T <= 32 ----------------
_M8_SRC = r"""''' + m8.MOE8_SRC + '''"""
_M8_CPP = r"""''' + m8.MOE8_CPP + '''"""
_F1_SRC = r"""''' + f1.MOE8_SRC + '''"""
_F1_CPP = r"""''' + f1.MOE8_CPP + '''"""
''' + w2q_src + '''
M8_VARIANTS = ''' + repr(variants) + '''
_M8_BUILDS = {}
_M8_THREADS = []
_M8_SUMMARY = []


def _m8_build(tag, kind, flags):
    try:
        if kind == "f1":
            _M8_BUILDS[tag] = load_inline("''' + lab_name + '''_" + tag, cpp_sources=_F1_CPP, cuda_sources=_F1_SRC,
                                          functions=["f1_run"], verbose=False,
                                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + list(flags))
        else:
            _M8_BUILDS[tag] = load_inline("''' + lab_name + '''_" + tag, cpp_sources=_M8_CPP, cuda_sources=_M8_SRC,
                                          functions=["moe8_run", "moe8c_run", "moe8c_slices"], verbose=False,
                                          extra_cuda_cflags=["-O3", "-gencode=arch=compute_90a,code=sm_90a"] + list(flags))
    except Exception as ex:  # diagnostics only
        _M8_BUILDS[tag] = ex


def _m8_start():
    import threading
    for t, kind, f, _ in M8_VARIANTS:
        th = threading.Thread(target=_m8_build, args=(t, kind, f))
        th.start()
        _M8_THREADS.append(th)


def _lab_m8(state, flush):
    import statistics
    for th in _M8_THREADS:
        th.join()
    print("m8: builds " + ", ".join(f"{k}={'ERR ' + repr(v)[:300] if isinstance(v, Exception) else 'ok'}" for k, v in _M8_BUILDS.items()), flush=True)
    w2q = _m8_w2q(state["w2"].view(32, 256, 32, 1152))
    G = torch.cuda.get_device_properties(0).multi_processor_count
    E0 = torch.empty(0, device="cuda")
    ls = torch.zeros(1, dtype=torch.int32, device="cuda")
    mods = [(t, kind, _M8_BUILDS.get(t), dyn) for t, kind, _, dyn in M8_VARIANTS]
    mods = [(t, kind, m, dyn) for t, kind, m, dyn in mods if m is not None and not isinstance(m, Exception)]
    zs = {t: torch.zeros((32 * 8, 4096), dtype=torch.float32, device="cuda") for t, _, _, _ in mods}
    pools = {t: torch.zeros(4, dtype=torch.int32, device="cuda") for t, _, _, _ in mods}
    dones = {t: torch.zeros(2, dtype=torch.int32, device="cuda") for t, _, _, _ in mods}
    for name, (bs, counts) in _DIAG_COUNTS.items():
        if bs > 32:
            continue
        d = _diag_inputs(bs, counts, "cuda")
        x = d["hidden_states"].contiguous(); ids = d["topk_ids"].contiguous(); wts = d["topk_weights"].contiguous()
        graphs = {}
        for _ in range(2):
            o = _lab_call(_module(), d, state)
        torch.cuda.synchronize()
        ref = o.float()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            _lab_call(_module(), d, state)
        graphs["base"] = (g, 0.0)
        for t, kind, m, dyn in mods:
            out = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
            z, pool, done = zs[t], pools[t], dones[t]
            if kind == "f1":
                def run(m=m, out=out, dyn=dyn, z=z, pool=pool, done=done):
                    m.f1_run(x, ids, ls, state["w1"], w2q, state["gs1"], state["gs2"], z, G, dyn, wts, state["postw"], out, pool, done)
            else:
                def run(m=m, out=out, dyn=dyn, z=z, pool=pool):
                    m.moe8_run(x, ids, ls, state["w1"], w2q, state["gs1"], state["gs2"], z, G | (dyn << 32), E0, E0, E0, E0, wts, pool)
                    m.moe8c_run(z, ids, ls, wts, state["postw"], out, E0, E0, state["gs2"], E0)
            try:
                for _ in range(2):
                    run()
                torch.cuda.synchronize()
                err = float((out.float() - ref).norm() / ref.norm().clamp(min=1e-12))
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    run()
                graphs[t] = (g, err, out)  # (keep the graph's output buffer alive)
            except Exception as ex:
                print(f"m8 {t} {name}: failed {repr(ex)[:200]}", flush=True)
        times = {t: [] for t in graphs}
        tags = list(graphs)
        for rep in range(30):
            for t in (tags if rep % 2 == 0 else tags[::-1]):
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); graphs[t][0].replay(); b.record()
                times[t].append((a, b))
        torch.cuda.synchronize()
        med = {t: statistics.median(a.elapsed_time(b) * 1e3 for a, b in v) for t, v in times.items()}
        line = f"m8 {name:4s}: " + " | ".join(f"{t} {med[t]:7.1f}" + (f" (err {graphs[t][1]:.1e})" if graphs[t][1] > 1e-6 else "") for t in tags)
        print(line, flush=True)
        _M8_SUMMARY.append(line)
        del graphs
'''
assert s.count('\ndef kernel_fn(') == 1
s = s.replace('\ndef kernel_fn(', code + '\n\ndef kernel_fn(', 1)
old = "    lab_th = _lab_start()\n"
assert s.count(old) == 1
s = s.replace(old, "    lab_th = _lab_start()\n    _m8_start()\n")
old2 = "    for _line in _LAB_KEY:\n"
assert s.count(old2) == 1
s = s.replace(old2, "    try:\n        _lab_m8(state, flush)\n    except Exception as ex:  # diagnostics only\n        print('m8 lab failed:', repr(ex)[:400], flush=True)\n" + old2)
old3 = "        print(_line.replace(\"lab \", \"sum \", 1), flush=True)\n"
assert s.count(old3) == 1
s = s.replace(old3, old3 + "    for _line in _M8_SUMMARY:\n        print(_line.replace(\"m8 \", \"sm8 \", 1), flush=True)\n")
open(lab, 'w').write(s)
print('appended fused-kernel lab to', lab, len(s), 'bytes; variants', [v[0] for v in variants])
