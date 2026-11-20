"""H200 A/B probe for two layer versions that share prepare() state and the main + MoE CUDA modules (identical
sources) and differ in attention and/or kernel_fn: out = B + A's source embedded; at the end of B's prepare(), A's
code is exec'd into its own namespace (its attention module compiled under its own name, main/MoE modules shared),
then every scored shape is timed judge-style on synthetic inputs (dist soft, spread agentic, page 1, cold L2,
graph replays, A and B alternating). Prints AB lines into the run log.
usage: python make_ab_layer.py A.py B.py out.py [reps]"""
import re, sys

OWN_MAIN = "--own-main" in sys.argv
OWN_MOE = "--own-moe" in sys.argv     # A's MoE module differs from B's: compile it under its own name
OWN_LT = "--own-lt" in sys.argv       # A tunes its own pinned cuBLASLt configs (GEMM output dtypes differ)
STRIP = "--strip" in sys.argv         # drop full-line // and # comments from A and B (file size < 1 MB)
SHARE_ATTN = "--share-attn" in sys.argv   # identical attention sources: A uses B's module, A's ATTN_SRC is dropped
SELF = None                          # --self '{"_KNOB": value, ...}': A = B with these globals (A.py ignored, nothing embedded)
ATTN_SWAP = "--attn-swap" in sys.argv   # A = B with A.py's ATTN_SRC / ATTN_CPP (B needs a global _ATTN_NAME)
if "--self" in sys.argv:
    k = sys.argv.index("--self")
    SELF = sys.argv[k + 1]
    del sys.argv[k:k + 2]
sys.argv = [a for a in sys.argv if a not in ("--own-main", "--own-moe", "--own-lt", "--strip", "--share-attn", "--attn-swap")]
A, B, OUT = sys.argv[1:4]
REPS = int(sys.argv[4]) if len(sys.argv) > 4 else 30
sa, sb = open(A).read(), open(B).read()


def _strip(src):
    """full-line comments only: lines whose first characters are // (CUDA sources) and python # comment lines
    (tokenize COMMENT tokens alone on their line); code and string contents untouched"""
    import io, tokenize
    s1 = "\n".join(l for l in src.split("\n") if not l.strip().startswith("//"))
    drop = {t.start[0] for t in tokenize.generate_tokens(io.StringIO(s1).readline)
            if t.type == tokenize.COMMENT and t.line.strip().startswith("#") and t.start[0] > 1}
    return "\n".join(l for i, l in enumerate(s1.split("\n"), 1) if i not in drop)


if STRIP:
    sa, sb = _strip(sa), _strip(sb)


def _attn_body(src):
    m = re.search(r'^ATTN_SRC\s*=\s*r?' + '"' * 3, src, re.M)
    assert m, "no ATTN_SRC"
    return m.end(), src.index('"' * 3, m.end())


if SHARE_ATTN:   # A's attention source must equal B's; blank A's copy (the probe rebinds A._attn_mod to B's module)
    ia, ja = _attn_body(sa)
    ib, jb = _attn_body(sb)
    assert sa[ia:ja] == sb[ib:jb], "--share-attn: A and B attention sources differ"
    sa = sa[:ia] + sa[ja:]
# A: its own attention module name; never runs its prepare
sa = re.sub(r'"muse_layer_v\d+[a-z]*_attn"', '"muse_layer_abA_attn"', sa)
assert '"muse_layer_abA_attn"' in sa
if OWN_MAIN:   # A's main module differs from B's (kernel signatures): compile it under its own name
    sa = re.sub(r'"muse_layer_v\d+[a-z]*"', '"muse_layer_abA"', sa)
    assert '"muse_layer_abA"' in sa
if OWN_MOE:
    sa = re.sub(r'"muse_layer_v\d+[a-z]*_moe"', '"muse_layer_abA_moe"', sa)
    assert '"muse_layer_abA_moe"' in sa

PROBE = r'''

_AB_SRC_A = __AB_SRC__


def _ab_probe(st):
    import types, statistics, time, math
    t_start = time.time()
    if _AB_SRC_A is None:   # self A/B: A = this module with _AB_SELF's globals
        A = None
    elif isinstance(_AB_SRC_A, tuple):   # attention swap: A = this module with A's ATTN_SRC / ATTN_CPP
        import types as _ty
        A = _ty.ModuleType("_abA")
        g_ = globals()
        A.__dict__.update(g_)
        for k_, v_ in list(A.__dict__.items()):
            if isinstance(v_, _ty.FunctionType) and v_.__globals__ is g_:
                A.__dict__[k_] = _ty.FunctionType(v_.__code__, A.__dict__, v_.__name__, v_.__defaults__, v_.__closure__)
        A.ATTN_SRC, A.ATTN_CPP = _AB_SRC_A
        A._ATTN_NAME = "muse_layer_abA_attn"
        A._attn = None
    else:
        A = types.ModuleType("_abA")
        exec(compile(_AB_SRC_A, "_abA.py", "exec"), A.__dict__)
    if A is not None:
      if True:
        if not __OWN_MAIN__:
            A._load = _load        # main module: identical source, shared
        if not __OWN_MOE__:
            A._moe_mod = _moe_mod      # MoE module: identical source, shared
        if "_proj_mod" in globals() and hasattr(A, "_proj_mod"):
            A._proj_mod = _proj_mod    # proj (qkv GEMV) module: shared
        if __SHARE_ATTN__:
            A._attn_mod = _attn_mod    # attention module: identical source, shared
        import threading
        fs = [A._attn_mod] + ([A._load] if __OWN_MAIN__ else []) + ([A._moe_mod] if __OWN_MOE__ else [])
        ths = [threading.Thread(target=f) for f in fs]
        for t in ths: t.start()
        for t in ths: t.join()
        A._attn_mod(); A._load(); A._moe_mod()
        if __OWN_LT__:   # A's own cuBLASLt picks (its GEMM output dtypes), on a shallow copy of the state
            sa_ = dict(_ab_stA(st))
            A._lt_tune(sa_, "cuda")
            _AB_STA[0] = sa_
    dev = "cuda"
    flush = torch.empty(64 << 20, dtype=torch.float32, device=dev).fill_(1.0)
    gen = torch.Generator(device=dev).manual_seed(4321)
    # the judge's residual-stream basis (a fixed mean direction + 4 shared directions, CPU generator seed 5354; its
    # router rows are aligned with this mean): routing then concentrates on hot experts as in the scored inputs
    _gb = torch.Generator().manual_seed(5354)
    mean = torch.randn((8192,), generator=_gb).to(dev)
    shared = torch.randn((4, 8192), generator=_gb).to(dev)
    shapes = [("decode 1", 1, 1), ("decode 16", 16, 1), ("decode 32", 32, 1),
              ("verify 1", 1, 8), ("verify 16", 16, 8), ("verify 32", 32, 8)]
    res = {}
    for lname, Bt, L in shapes:
        if time.time() - t_start > 170:   # prepare() limit 300 s: stop before the probe could push past it
            print(f"AB stopped at {lname}: time budget", flush=True)
            break
        for layer in ("sliding", "full"):
            T, ctx = Bt * L, 80000
            window = 2048 if layer == "sliding" else 0
            if Bt > 1:
                u = torch.rand((Bt,), generator=gen, device=dev)
                seq = (ctx * (1 + 0.075 * (2 * u - 1))).long().clamp(1, math.ceil(ctx * 1.075))
                longest = math.ceil(ctx * 1.075)
            else:
                seq = torch.full((Bt,), ctx, dtype=torch.int64, device=dev)
                longest = ctx
            max_pages = longest + L
            total = Bt * max_pages
            perm = torch.randperm(total, generator=gen, device=dev).to(torch.int32)
            page_table = torch.full((Bt, max_pages), -1, dtype=torch.int32, device=dev)
            pp = (seq + L).tolist()
            o = 0
            for b in range(Bt):
                page_table[b, :pp[b]] = perm[o:o + pp[b]]
                o += pp[b]
            positions = (seq[:, None] + torch.arange(L, device=dev)).reshape(-1)
            cache_loc = torch.gather(page_table.long(), 1, positions.view(Bt, L)).reshape(-1)
            uu = torch.randn((2, 64), generator=gen, device=dev)
            uu = uu * torch.rsqrt(uu.pow(2).mean(-1, keepdim=True))
            lo, hi = (0.3, 0.75) if layer == "sliding" else (0.5, 0.62)
            c2 = lo + (hi - lo) * torch.rand((2, 1), generator=gen, device=dev)
            kc = torch.empty((total, 1, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
            vc = torch.empty((total, 1, 2, 64), dtype=torch.float8_e4m3fn, device=dev)
            for at in range(0, total, 1 << 20):
                n = min(1 << 20, total - at)
                x = torch.randn((n, 2, 64), generator=gen, device=dev)
                kc.view(-1, 2, 64)[at:at + n] = (c2.sqrt() * uu + (1 - c2).sqrt() * x).to(torch.float8_e4m3fn)
                vc.view(-1, 2, 64)[at:at + n] = torch.randn((n, 2, 64), generator=gen, device=dev).to(torch.float8_e4m3fn)
            coef = torch.randn((T, 4), generator=gen, device=dev)
            scl = torch.ones((Bt, L, 1), device=dev)
            if 1 < L <= 8:
                scl[:, 1:] = 0.6   # draft rows of a verify block keep 60% of the shared structure
            scl = scl.reshape(T, 1)
            stream = (scl * (0.7 * mean + math.sqrt(0.9 / 4) * coef @ shared)
                      + (1 - 0.9 * scl * scl).sqrt() * torch.randn((T, 8192), generator=gen, device=dev))
            attn_input = (stream * torch.rsqrt(stream.pow(2).mean(-1, keepdim=True) + 1e-6)).to(torch.bfloat16)
            data = {"stream": stream, "attn_input": attn_input, "positions": positions, "cache_loc": cache_loc,
                    "cache_seqlens": (seq + L).to(torch.int32), "cu_seqlens_q": torch.arange(0, T + 1, L, dtype=torch.int32, device=dev),
                    "scheduler_metadata": None, "k_cache": kc, "v_cache": vc,
                    "k_scale": torch.tensor(1.0, device=dev), "v_scale": torch.tensor(1.0, device=dev),
                    "page_table": page_table, "seq_lens": seq.to(torch.int32),
                    "local_start": torch.tensor([0], dtype=torch.int32, device=dev),
                    "config": {"batch": Bt, "q_len": L, "tokens": T, "hidden": 8192, "num_q_heads": 16, "num_kv_heads": 2,
                               "head_dim": 64, "page_size": 1, "window": window, "rope_theta": 500000.0 if window else 0.0,
                               "qk_scale_factor": 5.4730064863875, "sm_scale": 0.125, "kv_scale": 1.0, "n_experts": 256,
                               "top_k": 8, "local_experts": 32}}
            # local_start as the judge sets it (case_fields): the 32-expert range the routing sends the most pairs to
            _ids = kernel_fn(data, st)[2]
            torch.cuda.synchronize()
            _pairs = torch.bincount((_ids.long() // 32).flatten(), minlength=8)
            data["local_start"].fill_(32 * int(_pairs.argmax().item()))
            torch.cuda.synchronize()
            graphs = []
            _rids = []
            for vname, vmod, vset in _AB_VARIANTS(A):
                g_ = vmod.__dict__ if vmod is not None else globals()
                saved = {k: g_[k] for k in vset}
                g_.update(vset)
                fn = (lambda d, m=vmod: m.kernel_fn(d, _ab_stA(st))) if vmod is not None else (lambda d: kernel_fn(d, st))
                s = torch.cuda.Stream()
                s.wait_stream(torch.cuda.current_stream())
                with torch.cuda.stream(s):
                    for _ in range(2):
                        _out = fn(data)
                torch.cuda.current_stream().wait_stream(s)
                torch.cuda.synchronize()
                _rids.append(_out[2].clone())
                g = torch.cuda.CUDAGraph()
                with torch.cuda.graph(g):
                    fn(data)
                torch.cuda.synchronize()
                g_.update(saved)
                graphs.append(g)
            _ls = int(data["local_start"].item())
            def _loc(ii):
                l_ = (ii.long() - _ls)
                return set(l_[(l_ >= 0) & (l_ < 32)].tolist())
            _nm = [v[0] for v in _AB_VARIANTS(A)]
            print(f"AB routes {lname:9s} {layer:7s}: " + "  ".join(f"{_nm[i]} {len(_loc(_rids[i]))}e/{int(((_rids[i].long() - _ls >= 0) & (_rids[i].long() - _ls < 32)).sum())}r"
                  + (f" d{int((_rids[i].sort(-1).values != _rids[0].sort(-1).values).sum())}" if i else "") for i in range(len(_rids))), flush=True)
            for g in graphs:
                for _ in range(3):
                    g.replay()
            torch.cuda.synchronize()
            nv = len(graphs)
            ts = [[] for _ in range(nv)]
            rat = [[] for _ in range(nv)]
            for r in range(__REPS__):
                order = [(r + i) % nv for i in range(nv)]
                if r % 2: order = order[::-1]
                t = [0.0] * nv
                for i in order:
                    flush.sum()
                    e0 = torch.cuda.Event(enable_timing=True); e1 = torch.cuda.Event(enable_timing=True)
                    e0.record(); graphs[i].replay(); e1.record()
                    torch.cuda.synchronize()
                    t[i] = e0.elapsed_time(e1) * 1000.0
                for i in range(nv):
                    ts[i].append(t[i]); rat[i].append(t[i] / t[0])
            med = [statistics.median(x) for x in ts]
            rr = [statistics.median(x) for x in rat]
            res[(lname, layer)] = (med, rr)
            names = [v[0] for v in _AB_VARIANTS(A)]
            print(f"AB {lname:9s} {layer:7s}: " + "  ".join(f"{names[i]} {med[i]:7.1f}" + (f" ({rr[i]:.4f})" if i else "") for i in range(nv)), flush=True)
            del graphs, kc, vc, data
            torch.cuda.empty_cache()
    names = [v[0] for v in _AB_VARIANTS(A)]
    for i in range(1, len(names)):
        lg = []
        line = []
        for lname, _, _ in shapes:
            if (lname, "full") not in res:
                continue
            ms, rs = res[(lname, "sliding")]
            mf, rf = res[(lname, "full")]
            a = 46 * ms[0] + 16 * mf[0]
            b = 46 * ms[0] * rs[i] + 16 * mf[0] * rf[i]
            lg.append(math.log(a / b))
            line.append(f"{lname} {a / b:.4f}")
        print(f"AB speedup {names[i]} over A: " + ", ".join(line) + f" | geomean {math.exp(sum(lg) / len(lg)):.4f}", flush=True)
    print(f"AB done ({time.time() - t_start:.0f} s)", flush=True)
'''
EXTRA = sys.argv[5] if len(sys.argv) > 5 else "[]"
import zlib, base64
if ATTN_SWAP:
    import re as _re2
    def _blk(src, name):
        m_ = _re2.search(r'^' + name + r'\s*=\s*r?"""', src, _re2.M)
        return src[m_.end():src.index('"""', m_.end())]
    _a_attn = (_blk(open(A).read(), "ATTN_SRC"), _blk(open(A).read(), "ATTN_CPP"))
    _packed = base64.b64encode(zlib.compress(repr(_a_attn).encode(), 9)).decode()
    _expr = "eval(__import__('zlib').decompress(__import__('base64').b64decode(" + repr(_packed) + ")).decode())"
else:
    _packed = base64.b64encode(zlib.compress(sa.encode(), 9)).decode()
    _expr = "__import__('zlib').decompress(__import__('base64').b64decode(" + repr(_packed) + ")).decode()"
PROBE = PROBE.replace("__AB_SRC__", "None" if SELF else _expr).replace("__REPS__", str(REPS)).replace("__OWN_MAIN__", str(OWN_MAIN)).replace("__OWN_MOE__", str(OWN_MOE)).replace("__OWN_LT__", str(OWN_LT)).replace("__SHARE_ATTN__", str(SHARE_ATTN))
PROBE += ('''

_AB_STA = [None]


def _ab_stA(st):
    """A's state: B's, except (--own-moe) private MoE scratch / control buffers in their initial state, so the two MoE
    kernels never see each other's counters or row sentinels."""
    if _AB_STA[0] is not None:
        return _AB_STA[0]
    if not __OWN_MOE__:
        return st
    if _AB_STA[0] is None:
        a = dict(st)
        for k in ("mctrl", "mss", "mxp", "mip"):
            a[k] = torch.zeros_like(st[k])
        for k in ("minter", "mzbuf"):
            a[k] = torch.full_like(st[k].view(torch.int16), -1).view(st[k].dtype)
        if "mprevr" in st:   # moe v107: the last call's routing per copy (32 = not local)
            a["mprevr"] = torch.full_like(st["mprevr"], 32)
        _AB_STA[0] = a
    return _AB_STA[0]


def _AB_VARIANTS(A):
    return [("A", A, {}) if A is not None else ("A", None, ''' + (SELF or "{}") + '''), ("B", None, {})] + [(n, None, d) for n, d in ''' + EXTRA + ''']
''').replace("__OWN_MOE__", str(OWN_MOE))
s = sb
i = s.index("\n\ndef _unpermute_quads(") if "\n\ndef _unpermute_quads(" in s else s.index("\n\ndef prepare(weights):")
s = s[:i] + PROBE + s[i:]
PROBE_CALL = "    try:\n        _ab_probe(st)\n    except Exception as _e:\n        import traceback\n        print('AB failed:', repr(_e), traceback.format_exc()[-2000:], flush=True)\n    return st\n"
old = "    _lt_tune(st, dev)\n    return st\n"
old2 = '    _lt_tune(st, dev)\n    print(f"prepare done in {_tp.time() - _tp0:.1f} s", flush=True)\n    return st\n'   # v301+
if s.count(old) == 1:
    s = s.replace(old, "    _lt_tune(st, dev)\n" + PROBE_CALL)
else:
    assert s.count(old2) == 1
    s = s.replace(old2, old2[:-len("    return st\n")] + PROBE_CALL)
s = re.sub(r'"muse_layer_(v\d+)(_attn|_moe|_pj)?"', lambda m: f'"muse_layer_{m.group(1)}ab{m.group(2) or ""}"', s)
open(OUT, "w").write(s)
print("wrote", OUT, len(s))
