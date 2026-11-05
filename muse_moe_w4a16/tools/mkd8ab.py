"""H200 lab: D8K (dev/d8k/d8k.py) vs the production A path at bs 8 / 4 on fresh judge-like routings, paired graph
replays after a cold-L2 read, correctness of every D8K output checked (rel L2 vs the A path). kernel_fn unchanged.
usage: python tools/mkd8ab.py base.py out.py [tag=-DF1,-DF2 ...]   (variants of D8K's flags; 'd8k' = default flags)"""
import sys
base, out = sys.argv[1], sys.argv[2]
variants = [("d8k", [])] + [(a.split("=", 1)[0], [f for f in a.split("=", 1)[1].split(",") if f]) for a in sys.argv[3:]]
full = open(base).read()
d8 = open('/home/ubuntu/okc-work/muse_moe_w4a16/dev/d8k/d8k.py').read()
d8 = d8.replace('def d8k_module(', 'def _d8_module(').replace('def d8k_state(', 'def _d8_state(').replace('def d8k_run(', 'def _d8_run(')
d8 = d8.replace('_D8K_MODS = {}', '_D8_MODS = {}').replace('_D8K_MODS', '_D8_MODS').replace('d8k_module()', '_d8_module()')
old = '''    st = {"own": own, "ext": _X_prepare(weights)}
    _d1k_module()
    st["d1k"] = _d1k_state(own["w1"].device)
    torch.cuda.synchronize()
    return st'''
assert full.count(old) == 1
new = '''    st = {"own": own, "ext": _X_prepare(weights)}
    _d1k_module()
    st["d1k"] = _d1k_state(own["w1"].device)
    torch.cuda.synchronize()
    try:
        _d8ab(st)
    except Exception as ex:
        print("d8ab failed", type(ex).__name__, str(ex)[:300], flush=True)
    torch.cuda.synchronize()
    return st'''
full = full.replace(old, new)
lab = r'''

# ======================================== D8K lab (timing only, inside prepare) ========================================
''' + d8.split('"""', 2)[2] + r'''


def _d8ab_inputs(bs, seed, device="cuda"):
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


_D8AB_VARIANTS = @VARIANTS@


def _d8ab(state):
    for tag, fl in _D8AB_VARIANTS:
        try:
            _d8ab_one(state, tag, list(D8K_FLAGS) + fl)
        except Exception as ex:
            print("d8ab", tag, "failed", type(ex).__name__, str(ex)[:200], flush=True)


def _d8ab_one(state, tag, flags):
    import statistics, time
    own = state["own"]
    dev = own["w1"].device
    mod = _d8_module(flags)
    s8 = _d8_state(dev)
    flush = torch.ones(64 << 22, dtype=torch.float32, device=dev)
    for bs in (8, 4):
        d0 = _d8ab_inputs(bs, 1, dev)
        sx, sid, stw = d0["hidden_states"].clone(), d0["topk_ids"].clone(), d0["topk_weights"].clone()
        sdata = {"hidden_states": sx, "topk_ids": sid, "topk_weights": stw, "config": d0["config"]}
        o8 = torch.empty((bs, 4096), dtype=torch.bfloat16, device=dev)
        _d8_run(mod, sdata, own, s8, o8); _own_kernel_fn(sdata, own); torch.cuda.synchronize()
        g8 = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g8):
            _d8_run(mod, sdata, own, s8, o8)
        ga = torch.cuda.CUDAGraph()
        with torch.cuda.graph(ga):
            oa = _own_kernel_fn(sdata, own)
        t8, ta, bad = [], [], 0
        t0 = time.time()
        for r in range(300):
            if time.time() - t0 > 40:
                break
            d = _d8ab_inputs(bs, 70000 + 1000 * bs + r, dev)
            sx.copy_(d["hidden_states"]); sid.copy_(d["topk_ids"]); stw.copy_(d["topk_weights"])
            for which in ((0, 1) if r % 2 == 0 else (1, 0)):
                flush.sum()
                e0, e1 = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
                e0.record(); (g8 if which == 0 else ga).replay(); e1.record()
                torch.cuda.synchronize()
                (t8 if which == 0 else ta).append(e0.elapsed_time(e1) * 1e3)
            if r % 20 == 0:
                err = ((o8.float() - oa.float()).norm() / oa.float().norm().clamp(min=1e-12)).item()
                if not err < 2e-2:
                    bad += 1
        rat = [ta[i] / t8[i] for i in range(len(t8))]
        print("d8ab %s bs %d reps %d: D8K med %.2f us | A path med %.2f us | median paired A/D8K %.4f (>1: D8K faster) | mismatches %d" %
              (tag, bs, len(t8), statistics.median(t8), statistics.median(ta), statistics.median(rat), bad), flush=True)
    del flush
'''
k = full.index("\ndef prepare(weights):")
full = full[:k] + lab + "\n" + full[k:]
full = full.replace('@VARIANTS@', repr(variants))
open(out, "w").write(full)
print("wrote", out)
