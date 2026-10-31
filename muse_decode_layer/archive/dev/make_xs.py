"""H200 in-layer stamp probe of the external (alygg77) MoE kernel: out = src + a probe at the end of prepare() that, for
each selected shape (synthetic judge-like inputs, as dev/make_tl.py), runs kernel_fn eagerly with the external kernel's
-DOKC_DEBUG=1 build and prints per-CTA globaltimer stamps (entry before the PDL wait, routed, gathered, joined, phase A
end, phase B end): min / median / max over CTAs, median of 5 calls. The cuBLASLt search is off (prepare time).
usage: python dev/make_xs.py src.py out.py [shapes, default v16s,v32s,v32f,v16f]"""
import re, sys

SRC, OUT = sys.argv[1:3]
SHAPES = sys.argv[3] if len(sys.argv) > 3 else "v16s,v32s,v32f,v16f"
s = open(SRC).read()
tl = open("dev/make_tl.py").read()
a = tl.index("PROBE = r'''") + len("PROBE = r'''")
b = tl.index("            _ids = kernel_fn(data, st)[2]")
gen_part = tl[a:b].replace("def _tl_probe(st):", "def _xs_probe(st):").replace('_sel = os.environ.get("TL_SHAPES")', f'_sel = "{SHAPES}"')
probe = gen_part + r'''            _ids = kernel_fn(data, st)[2]
            torch.cuda.synchronize()
            _pairs = torch.bincount((_ids.long() // 32).flatten(), minlength=8)
            data["local_start"].fill_(32 * int(_pairs.argmax().item()))
            torch.cuda.synchronize()
            rows = []
            for rep in range(7):
                _XS_DBG.zero_()
                flush.sum()
                kernel_fn(data, st)
                torch.cuda.synchronize()
                if rep < 2:
                    continue
                d = _XS_DBG.view(-1, 8)[:st["xmoe"]["grid"]].cpu().double()
                t0 = d[:, 0].min()
                rows.append({k: [(d[c, k] - t0).item() / 1e3 for c in range(d.shape[0])] for k in (0, 1, 7, 6, 2, 3, 4, 5)})
            med = statistics.median
            out = []
            for k, lbl in ((0, "entry"), (1, "routed"), (7, "gathered"), (6, "joined"), (2, "Aend"), (3, "Bend"), (4, "barrier"), (5, "final")):
                out.append(f"{lbl} {med([min(r[k]) for r in rows]):.1f}/{med([med(r[k]) for r in rows]):.1f}/{med([max(r[k]) for r in rows]):.1f}")
            print(f"XS {lname:3s} {layer:7s} T {T}: " + " | ".join(out), flush=True)
            del kc, vc, data
            torch.cuda.empty_cache()
    print(f"XS done ({time.time() - t_start:.0f} s)", flush=True)


_XS_DBG = None
_XS_MOD = []


def _xs_build(sfx):   # the external kernel's debug build (OKC_DEBUG is unguarded in its source: guard it for this build)
    global _X_CUDA_SRC
    src0 = _X_CUDA_SRC
    _X_CUDA_SRC = src0.replace("#define OKC_DEBUG 0", "#ifndef OKC_DEBUG\n#define OKC_DEBUG 0\n#endif")
    try:
        _XS_MOD.append(_X__ext(tuple(_X__main_defines(sfx)) + sfx + ("-DOKC_DEBUG=1",)))
    finally:
        _X_CUDA_SRC = src0


def _xs_run(st_, pn, ids, wts, moe, data, T):
    xs = st_["xmoe"]
    xe = _XS_MOD[0]
    xe.okc_set_pdl(1 if _X_PDL else 0)
    for m0 in range(0, T, _X_CHUNK_TOKENS):
        m1 = min(T, m0 + _X_CHUNK_TOKENS)
        xe.okc_run(xs["w"], xs["scratch"] + [_XS_DBG], pn[m0:m1], ids[m0:m1], wts[m0:m1], moe[m0:m1], data["local_start"], xs["cnt"], xs["grid"])

'''
assert s.count("\n\ndef _xmoe_run(") == 1
s = s.replace("\n\ndef _xmoe_run(", "\n\n" + probe + "\n\ndef _xmoe_run(", 1)
# the debug build compiles beside the others (thread started with the external MAIN build)
old = """        ths.append(_thx.Thread(target=_xrun))
        ths[-1].start()
"""
assert s.count(old) == 1
s = s.replace(old, old + """        ths.append(_thx.Thread(target=lambda: _xs_build(_xs)))   # xs probe: debug build
        ths[-1].start()
""")
old2 = "    _lt_tune(st, dev)\n    return st\n"
assert s.count(old2) == 1
s = s.replace(old2, """    _lt_tune(st, dev)
    try:
        global _XS_DBG, _xmoe_run
        _XS_DBG = torch.zeros(256 * 8, dtype=torch.int64, device=dev)
        _keep = _xmoe_run
        _xmoe_run = _xs_run
        _xs_probe(st)
        _xmoe_run = _keep
    except Exception as _e:
        import traceback
        print('XS failed:', repr(_e), traceback.format_exc()[-2000:], flush=True)
    return st
""")
s = s.replace('_LT_SEARCH = int(os.environ.get("MUSE_LT_SEARCH", "1"))', '_LT_SEARCH = int(os.environ.get("MUSE_LT_SEARCH", "0"))')
s = re.sub(r'"muse_layer_(v\d+)(_[a-z0-9]+)?"', lambda m: f'"muse_layer_{m.group(1)}xs{m.group(2) or ""}"', s)
compile(s, OUT, "exec")
open(OUT, "w").write(s)
print("wrote", OUT, len(s.encode()))
