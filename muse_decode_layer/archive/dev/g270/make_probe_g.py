"""H200 probe: the T > 32 projection GEMMs, judge-style, inside prepare() of a real layer (tests pass):
the layer's pinned cuBLASLt configs, deep_gemm.bf16_gemm_nt, flashinfer cudnn mm_bf16, and CUTLASS sm90 configs
(dev/g270/cg.py, compiled in background threads from the start of prepare). Prints 'GB' lines.
usage: python make_probe_g.py layer.py out.py"""
import sys
sys.path.insert(0, "/home/ubuntu/okc-work/muse_decode_layer/dev/g270")
import cg
LAY, OUT = sys.argv[1:3]
s = open(LAY).read()
CFGS = [("s_c128x64x128", 128, 64, 128, 1, 1, 0, 1, 1, "bf16"), ("n_c128x128x64", 128, 128, 64, 1, 1, 0, 1, 0, "bf16"),
        ("s_c128x128x64f", 128, 128, 64, 1, 1, 0, 1, 1, "f32"), ("n_c128x128x64f", 128, 128, 64, 1, 1, 0, 1, 0, "f32")]
mods_src = {c[0]: cg.make_src([c]) for c in CFGS}
probe = r'''

_GB_CFGS = __CFGS__
_GB_SRC = __SRC__
_GB_MODS = {}
_GB_TH = []


def _gb_start():
    import threading
    flags = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "-std=c++20", "--expt-relaxed-constexpr", "-DCUTLASS_ENABLE_GDC_FOR_SM90",
             "-I" + "__INC__", "-I" + "__INC__".replace("/include", "/tools/util/include"), "-diag-suppress", "177,20012,20013,20014,20015,3189"]

    def b(c):
        try:
            src, cpp, fns = _GB_SRC[c[0]]
            _GB_MODS[c[0]] = load_inline("gbp_" + c[0], cpp_sources=cpp, cuda_sources=src, functions=fns, extra_cuda_cflags=flags, verbose=False)
        except Exception as e:
            print("GB build failed", c[0], repr(e)[-200:], flush=True)
    for c in _GB_CFGS:
        t = threading.Thread(target=b, args=(c,)); t.start(); _GB_TH.append(t)


def _gb_probe(st):
    import time, statistics
    t0 = time.time()
    for t in _GB_TH:
        t.join()
    print(f"GB cutlass modules {sorted(_GB_MODS)} ready at +{time.time() - t0:.0f} s", flush=True)
    dev = "cuda"
    ext = _load()
    flush = torch.ones(64 << 20, dtype=torch.float32, device=dev)
    wsb = torch.zeros(256 << 20, dtype=torch.uint8, device=dev)
    try:
        import deep_gemm
    except Exception:
        deep_gemm = None
    try:
        import flashinfer.gemm as fg
    except Exception:
        fg = None
    odt = {"qkv": torch.bfloat16, "o": torch.bfloat16, "unp": torch.bfloat16, "pr": torch.float32}
    MC = {"hn": (1, 8), "n3": (3, 9), "s2": (2, 1), "d": (1, 3), "kn": (1, 10)}
    for (nm, T), cands in _LT_CANDS.items():
        if time.time() - t0 > 150:
            print("GB stopped: time budget", flush=True)
            break
        w = st[_LT_W[nm]]
        wT = st[_LT_W[nm] + "_T"]
        N, K = w.shape
        x = torch.randn((T, K), device=dev).to(torch.bfloat16)
        ref = torch.mm(x.float(), w.float().t())
        cl = []
        for L_, cfg in cands[:3]:
            ct = torch.tensor(list(cfg) + [0], dtype=torch.int64)
            o = torch.empty((T, N), dtype=odt[nm], device=dev)
            cl.append((f"pin{L_}:{cfg[1]}", (lambda L_=L_, ct=ct, o=o: ext.lts_run(x, wT if L_ & 1 else w, o, ct, st["lt_ws"], L_)), o))
        if deep_gemm is not None:
            o = torch.empty((T, N), dtype=odt[nm], device=dev)
            cl.append(("deepgemm", (lambda o=o: deep_gemm.bf16_gemm_nt(x, w, o)), o))
        if fg is not None:
            o = torch.empty((T, N), dtype=odt[nm], device=dev)
            cl.append(("cudnn", (lambda o=o: fg.mm_bf16(x, wT, out=o, out_dtype=odt[nm], backend="cudnn")), o))
        for c in _GB_CFGS:
            if c[0] not in _GB_MODS or (c[9] == "f32") != (odt[nm] == torch.float32):
                continue
            m = getattr(_GB_MODS[c[0]], c[0])
            for md, (sp, mo) in MC.items():
                o = torch.empty((T, N), dtype=odt[nm], device=dev)
                if m(x, w, o, wsb, sp, mo, 0, 1) < 0:
                    continue
                cl.append((f"{c[0]}:{md}", (lambda m=m, o=o, sp=sp, mo=mo: m(x, w, o, wsb, sp, mo, 0, 0)), o))
        graphs = []
        for lab, f, o in cl:
            try:
                if f() not in (None, 0) and not isinstance(f(), torch.Tensor):
                    pass
                torch.cuda.synchronize()
                err = ((o.float() - ref).norm() / ref.norm()).item()
                if not err < 1e-2:
                    continue
                s_ = torch.cuda.Stream(); s_.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s_):
                    f(); f()
                torch.cuda.current_stream().wait_stream(s_); torch.cuda.synchronize()
                gr = torch.cuda.CUDAGraph()
                with torch.cuda.graph(gr):
                    f()
                graphs.append((lab, gr))
            except Exception as e:
                print(f"GB {nm} T={T} {lab} failed {repr(e)[:120]}", flush=True)
        ts = {lab: [] for lab, _ in graphs}
        for r in range(16):
            for lab, gr in (graphs if r % 2 == 0 else list(reversed(graphs))):
                flush.sum()
                a, b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                a.record(); gr.replay(); b.record(); ts[lab].append((a, b))
        torch.cuda.synchronize()
        med = sorted(((statistics.median(a.elapsed_time(b) for a, b in v) * 1e3, lab) for lab, v in ts.items()))
        print(f"GB {nm} T={T}: " + "  ".join(f"{lab} {v:.1f}" for v, lab in med[:8]), flush=True)
        del graphs
    print(f"GB done ({time.time() - t0:.0f} s)", flush=True)
'''
probe = (probe.replace("__CFGS__", repr(CFGS)).replace("__SRC__", repr(mods_src)).replace("__INC__", cg.INC))
i = s.index("\n\ndef _unpermute_quads(") if "\n\ndef _unpermute_quads(" in s else s.index("\n\ndef prepare(")
s = s[:i] + probe + s[i:]
old = "def prepare(weights):\n"
assert s.count(old) == 1
s = s.replace(old, old + "    _gb_start()\n")
old = "    _lt_tune(st, dev)\n    return st\n"
assert s.count(old) == 1
s = s.replace(old, "    _lt_tune(st, dev)\n    try:\n        _gb_probe(st)\n    except Exception as _e:\n        import traceback\n        print('GB failed:', repr(_e), traceback.format_exc()[-1500:], flush=True)\n    return st\n")
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
