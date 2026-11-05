"""H200 lab for the A path (our own A-only builds, bs 2..16): prepare() compiles flag variants of the production A-only
builds (b8 for bs <= 8, b32 MPASS for bs 9..16) in parallel and times them graph-to-graph with a cold L2 on judge-like
routings and the decode layer's routings (sorted tokens per local expert), next to a separately compiled 'nul' (the
production flags: controls for build / placement effects). kernel_fn is the base's (the judge's tests run it).
Variant flags are appended after BASE_FLAGS + bucket flags + EXTRA_FLAGS (use -UNAME,-DNAME=v to override a define).
usage: python tools/mkalab.py base.py out.py 'tag=-UDEPTHF,-DDEPTHF=3' ...   (a 'nul' variant is always added)"""
import sys

base, out = sys.argv[1], sys.argv[2]
specs = [("nul", [])]
for a in sys.argv[3:]:
    tag, fl = a.split("=", 1)
    specs.append((tag, [f for f in fl.split(",") if f]))
src = open(base).read()
assert "\ndef _own_kernel_fn(" in src and "\ndef prepare(" in src
lab = r'''

# ======================================== A-path lab (timing only, inside prepare) ========================================
_ALAB_VARIANTS = @VARIANTS@
# (bs, seed) judge-like routings (normal popularity, busiest GPU relabel) and (bs, counts) decode-layer routings
_ALAB_JUDGE = [(8, 61001), (8, 61002), (8, 61003), (8, 61004), (16, 62001), (16, 62002), (16, 62003), (16, 62004),
               (4, 63001), (12, 63002)]
_ALAB_LAYER = [(8, [4, 3, 3, 2, 1, 1]), (8, [5, 2, 2, 2, 2, 2, 1, 1, 1]), (16, [12, 5, 3, 3, 2, 1, 1, 1, 1]),
               (16, [16, 4, 3, 3, 2, 2, 2, 1])]


def _alab_judge_inputs(bs, seed, device="cuda"):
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
    return {"hidden_states": x, "topk_ids": ids.to(torch.int32).contiguous(),
            "topk_weights": (routed.values / routed.values.sum(-1, keepdim=True)).float().contiguous(),
            "config": {"bs": bs, "local_start": 0, "local_count": 32}}


def _alab_layer_inputs(bs, counts, seed, device="cuda"):
    import random
    rng = random.Random(seed)
    experts = rng.sample(range(32), len(counts))
    rows = [[] for _ in range(bs)]
    for e, c in zip(experts, counts):
        for t in rng.sample(range(bs), c):
            rows[t].append(e)
    for t in range(bs):
        rows[t] = rows[t] + rng.sample(range(32, 256), 8 - len(rows[t]))
        rng.shuffle(rows[t])
    gen = torch.Generator(device=device).manual_seed(seed)
    w = torch.rand((bs, 8), generator=gen, device=device) + 0.05
    return {"hidden_states": torch.randn((bs, 4096), generator=gen, device=device).to(torch.bfloat16),
            "topk_ids": torch.tensor(rows, dtype=torch.int32, device=device),
            "topk_weights": (w / w.sum(-1, keepdim=True)).float().contiguous(),
            "config": {"bs": bs, "local_start": 0, "local_count": 32}}


def _alab_build(tag, flags, b):
    fl = ["-O3", "-gencode=arch=compute_90a,code=sm_90a", "--use_fast_math", "-lineinfo"] + BASE_FLAGS + _bucket_flags(b) + \
         EXTRA_FLAGS + list(flags)
    return load_inline("alab_@LAB@_" + tag + f"_b{b}", cpp_sources=CPP_SRC, cuda_sources=CUDA_SRC, functions=["moe_forward"],
                       extra_cuda_cflags=fl, verbose=False)


_alab_orig_prepare = prepare


def prepare(weights):
    import statistics, time
    from concurrent.futures import ThreadPoolExecutor
    t0 = time.time()
    with ThreadPoolExecutor(max_workers=8) as ex:
        futs = {(tag, b): ex.submit(_alab_build, tag, flags, b) for tag, flags in _ALAB_VARIANTS for b in (8, 32)}
        state = _alab_orig_prepare(weights)
        mods = {}
        for k, f in futs.items():
            try:
                mods[k] = f.result()
            except Exception as e:  # diagnostics only
                print(f"alab build {k} failed: {str(e)[-300:]}", flush=True)
    print(f"alab builds ready after {time.time() - t0:.0f} s", flush=True)
    own = state["own"]
    # each variant gets its own copy of the kernel's mutable buffers (sentinels, deferred-restore record, counters):
    # modules that alternate on one set of buffers can deadlock (seen locally), the production flow never does that
    vown = {}
    for t, _ in _ALAB_VARIANTS:
        o = dict(own)
        for k in ("inter", "zbuf", "prevr", "ctrl", "xp", "ip"):
            o[k] = own[k].clone()
        vown[t] = o
    torch.cuda.synchronize()
    flush = torch.ones(64 << 20, dtype=torch.float32, device="cuda")
    cases = [("J", bs, s, _alab_judge_inputs(bs, s)) for bs, s in _ALAB_JUDGE] + \
            [("L", bs, i, _alab_layer_inputs(bs, c, 70001 + i)) for i, (bs, c) in enumerate(_ALAB_LAYER)]
    tot = {}
    for kind, bs, s, d in cases:
        b = 8 if bs <= 8 else 32
        tags = [t for t, _ in _ALAB_VARIANTS if (t, b) in mods]
        graphs, ref = {}, None
        print(f"alab step {kind}{bs} s{s}", flush=True)
        for t in tags:
            m = mods[(t, b)]
            def fn(d=d, m=m, ov=vown[t]):
                out = torch.empty((bs, 4096), dtype=torch.bfloat16, device="cuda")
                m.moe_forward(d["hidden_states"], d["topk_ids"], d["topk_weights"], 0, ov["w1"], ov["w2"], ov["gs1"],
                              ov["gs2"], ov["postw"], ov["inter"], ov["zbuf"], out, ov["ctrl"], ov["xp"], ov["ip"],
                              ov["prevr"], ov["grid"], RR)
                return out
            for _ in range(2):
                o = fn()
                torch.cuda.synchronize()
            if ref is None:
                ref = o.float().clone()
            err = float((o.float() - ref).norm() / ref.norm().clamp(min=1e-12))
            g = torch.cuda.CUDAGraph()
            with torch.cuda.graph(g):
                fn()
            graphs[t] = (g, err)
            print(f"alab step {kind}{bs} s{s} {t} captured", flush=True)
        times = {t: [] for t in tags}
        ev_a, ev_b = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
        for rep in range(40):
            order = tags[rep % len(tags):] + tags[:rep % len(tags)]
            for t in (order if rep % 2 == 0 else order[::-1]):
                flush.sum()
                ev_a.record(); graphs[t][0].replay(); ev_b.record()
                ev_b.synchronize()
                times[t].append(ev_a.elapsed_time(ev_b) * 1e3)
        med = {t: statistics.median(v) for t, v in times.items()}
        key = f"{kind}{bs}"
        for t in tags:
            tot.setdefault(key, {}).setdefault(t, 0.0)
            tot[key][t] += med[t]
        ids = d["topk_ids"].long().flatten()
        cnt = torch.bincount(ids[(ids >= 0) & (ids < 32)], minlength=32)
        cs = sorted(cnt[cnt > 0].tolist(), reverse=True)
        print(f"alab {key} s{s} ne={len(cs)} max={cs[0]}: " + " | ".join(
            f"{t} {med[t]:6.1f}" + (f" (err {graphs[t][1]:.1e})" if graphs[t][1] > 1e-2 else "") for t in tags), flush=True)
        del graphs
    for key, v in tot.items():
        r = v.get("nul")
        print(f"alab total {key}: " + " | ".join(f"{t} {x:8.1f} ({100 * (x / r - 1):+.2f}%)" for t, x in v.items()), flush=True)
    return state
'''
lab = lab.replace("@VARIANTS@", repr(specs)).replace("@LAB@", out.split("/")[-1].replace(".py", "").replace("sub_", ""))
open(out, "w").write(src + lab)
compile(src + lab, out, "exec")
print("wrote", out, "variants", [t for t, _ in specs])
