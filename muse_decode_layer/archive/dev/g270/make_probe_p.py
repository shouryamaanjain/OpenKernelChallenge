"""H200 probe: pg2 (dev/g270/pg2.py) vs the layer's pinned cuBLASLt configs for the T > 32 projection GEMMs, judge-style
(CUDA-graph replays, 256 MB read flush, alternating order, median), inside prepare() of a real layer (tests pass).
The pg2 modules compile in background threads from the start of prepare(). Prints 'GP' lines.
usage: python make_probe_p.py layer.py out.py"""
import sys
sys.path.insert(0, "/home/ubuntu/okc-work/muse_decode_layer/dev/g270")
import pg2
LAY, OUT = sys.argv[1:3]
s = open(LAY).read()
# (gemm, T) -> [(NW, S, MC, RED)]
CANDS = {
    ("qkv", 128): [(72, 4, 1, 1), (144, 8, 1, 1), (144, 8, 2, 1)],
    ("o", 128): [(64, 1, 1, 0), (64, 1, 2, 0), (128, 2, 1, 2)],
    ("unp", 128): [(64, 1, 1, 0), (64, 1, 2, 0), (128, 2, 1, 2)],
    ("pr", 128): [(72, 2, 1, 1), (64, 2, 1, 2), (144, 4, 2, 1)],
    ("qkv", 256): [(72, 4, 1, 1), (144, 8, 1, 1)],
    ("o", 256): [(64, 1, 1, 0), (128, 2, 1, 2)],
    ("unp", 256): [(64, 1, 1, 0), (128, 2, 1, 2)],
    ("pr", 256): [(72, 2, 1, 1), (64, 2, 1, 2)],
}
ODT = {"qkv": "bf16", "o": "bf16", "unp": "bf16", "pr": "f32"}
cfgs = []
for (nm, T), cl in CANDS.items():
    for NW, S, MC, RED in cl:
        c = (T, NW, pg2.stages(T, NW, RED), MC, RED, ODT[nm])
        if c not in cfgs:
            cfgs.append(c)
# modules: one per (T, out, RED), compiled in parallel threads; one shared base source (instantiations made at runtime)
groups = {}
for c in cfgs:
    groups.setdefault(f"gp_{c[0]}_{c[5]}_{c[4]}", []).append(c)
base = pg2.make_src([])[0]
base = base[: base.index("template <> struct MMA<")] if "template <> struct MMA<" in base else base
import re
wr = "".join(pg2.pg.mma_wrapper(n) for n in sorted({c[1] for c in cfgs}))
full = pg2.pg.HEAD + "__WRAPPERS__" + pg2.HEAD2
full = "\n".join(l for l in full.split("\n") if not re.match(r"\s*//", l))
srcs = {"base": full, "wrappers": wr, "groups": groups}
probe = r'''

_GP_CANDS = __CANDS__
_GP_ODT = __ODT__
_GP_SRC = __SRC__
_GP_MODS = {}
_GP_TH = []


def _gp_start():
    import threading
    flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20"]

    def b(k):
        try:
            body, cpp, fns = [_GP_SRC["base"].replace("__WRAPPERS__", _GP_SRC["wrappers"])], [], []
            for (T, NW, ST, MC, RED, out) in _GP_SRC["groups"][k]:
                nm = f"pg2_{T}_{NW}_{ST}_{MC}_{RED}_{out}"
                ot = "__nv_bfloat16" if out == "bf16" else "float"
                sig = f"int64_t {nm}(torch::Tensor x, torch::Tensor w, torch::Tensor out, torch::Tensor ws, torch::Tensor cnt, int64_t S, int64_t pdl)"
                body.append(f"{sig} {{ return pg2_run<{T}, {NW}, {ST}, {MC}, {RED}, {ot}>(x, w, out, ws, cnt, S, pdl); }}\n")
                cpp.append(sig + ";"); fns.append(nm)
            _GP_MODS[k] = load_inline(k, cpp_sources="\n".join(cpp), cuda_sources="".join(body), functions=fns, extra_cuda_cflags=flags, verbose=False)
        except Exception as e:
            print("GP build failed", k, repr(e)[-300:], flush=True)
    for k in _GP_SRC["groups"]:
        t = threading.Thread(target=b, args=(k,)); t.start(); _GP_TH.append(t)


def _gp_fn(T, NW, S, MC, RED, out):
    sb = (T + NW) * 128
    xch = (T // 128) * 64 * NW * 4 if RED == 2 else 0
    st = 1
    while (st + 1) * sb + xch + 16 * (st + 1) + 1024 <= 232448:
        st += 1
    k = f"gp_{T}_{out}_{RED}"
    m = _GP_MODS.get(k)
    return None if m is None else getattr(m, f"pg2_{T}_{NW}_{st}_{MC}_{RED}_{out}", None)


def _gp_probe(st):
    import time, statistics
    t0 = time.time()
    for t in _GP_TH:
        t.join()
    print(f"GP modules {sorted(_GP_MODS)} ready at +{time.time() - t0:.0f} s", flush=True)
    dev = "cuda"
    ext = _load()
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    wsp = torch.zeros(64 << 20, dtype=torch.float32, device=dev)
    odt = {"qkv": torch.bfloat16, "o": torch.bfloat16, "unp": torch.bfloat16, "pr": torch.float32}
    for (nm, T), pcands in _GP_CANDS.items():
        if time.time() - t0 > 120:
            print("GP stopped: time budget", flush=True)
            break
        w = st[_LT_W[nm]]
        wT = st[_LT_W[nm] + "_T"]
        N, K = w.shape
        x = torch.randn((T, K), device=dev).to(torch.bfloat16)
        ref = torch.mm(x.float(), w.float().t())
        cl = []
        for L_, cfg in _LT_CANDS[(nm, T)][:3]:
            ct = torch.tensor(list(cfg) + [0], dtype=torch.int64)
            o = torch.empty((T, N), dtype=odt[nm], device=dev)
            cl.append((f"pin{L_}:{cfg[1]}", (lambda L_=L_, ct=ct, o=o: ext.lts_run(x, wT if L_ & 1 else w, o, ct, st["lt_ws"], L_)), o))
        for NW, S, MC, RED in pcands:
            fn = _gp_fn(T, NW, S, MC, RED, _GP_ODT[nm])
            if fn is None:
                continue
            o = torch.empty((T, N), dtype=odt[nm], device=dev)
            cnt = torch.zeros(N // NW, dtype=torch.int32, device=dev)
            cl.append((f"pg{NW}/{S}/{MC}/{RED}", (lambda fn=fn, o=o, cnt=cnt, S=S: fn(x, w, o, wsp, cnt, S, 0)), o))
        graphs = []
        for lab, f, o in cl:
            try:
                ok = True
                for _ in range(2):
                    o.zero_()
                    r = f()
                    torch.cuda.synchronize()
                    if isinstance(r, int) and r != 0:
                        print(f"GP {nm} T={T} {lab} launch {r}", flush=True); ok = False; break
                    err = ((o.float() - ref).norm() / ref.norm()).item()
                    if not err < 1e-2:
                        print(f"GP {nm} T={T} {lab} BAD err {err:.2e}", flush=True); ok = False; break
                if not ok:
                    continue
                s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s_):
                    f(); f()
                torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    f()
                graphs.append((lab, gr, o))
            except Exception as e:
                print(f"GP {nm} T={T} {lab} failed {repr(e)[:160]}", flush=True)
        ts = {lab: [] for lab, _, _ in graphs}
        for r in range(20):
            for lab, gr, _ in (graphs if r % 2 == 0 else list(reversed(graphs))):
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); b.record(); ts[lab].append((a, b))
        torch.cuda.synchronize()
        for lab, gr, o in graphs:
            err = ((o.float() - ref).norm() / ref.norm()).item()
            if not err < 1e-2:
                print(f"GP {nm} T={T} {lab} BAD after replays {err:.2e}", flush=True)
        med = sorted(((statistics.median(a.elapsed_time(b) for a, b in v) * 1e3, lab) for lab, v in ts.items()))
        print(f"GP {nm} T={T}: " + "  ".join(f"{lab} {v:.1f}" for v, lab in med), flush=True)
        del graphs
    print(f"GP done ({time.time() - t0:.0f} s)", flush=True)
'''
probe = probe.replace("__CANDS__", repr(CANDS)).replace("__ODT__", repr(ODT)).replace("__SRC__", repr(srcs))
i = s.index("\n\ndef prepare(")
s = s[:i] + probe + s[i:]
old = "def prepare(weights):\n"
assert s.count(old) == 1
s = s.replace(old, old + "    _gp_start()\n")
old = "    _lt_tune(st, dev)\n    return st\n"
assert s.count(old) == 1
s = s.replace(old, "    _lt_tune(st, dev)\n    try:\n        _gp_probe(st)\n    except Exception as _e:\n        import traceback\n        print('GP failed:', repr(_e), traceback.format_exc()[-1500:], flush=True)\n    return st\n")
# release form: drop comment-only lines (CUDA // and Python '# ') as for ab70
s = "\n".join(l for l in s.split("\n") if not re.match(r"\s*//", l) and not re.match(r"\s*# ", l))
open(OUT, "w").write(s)
print("wrote", OUT, len(s), "modules", {k: len(v) for k, v in groups.items()})
