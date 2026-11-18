# Inputs for the go/no-go: the harness's generate_input (layout "a": pages scattered by a random permutation of a
# batch * max_pages pool) and layout "b": the same RNG stream and values, but each request's tokens occupy consecutive
# cache rows (perm = arange, request b at rows offsets[b] .. offsets[b] + n_b - 1), as after a long prefill.
import math
import os
import sys

import torch

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import reference as R  # noqa: E402  (copy of muse_attention_decode/reference.py)

SEEDS = {1: 607, 16: 609, 32: 611}  # the scored verify seeds (sliding); full uses seed + 1


def case(batch, layer):
    """The scored verify recipe: ctx 80000, page 1, q_len 8, tp8; agentic spread for batch > 1; soft keys on sliding,
    coherent values on full."""
    seed = SEEDS.get(batch, 700 + 2 * batch) + (1 if layer == "full" else 0)
    return dict(batch=batch, ctx=80000, heads="tp8", layer=layer, page=1, q_len=8,
                spread="agentic" if batch > 1 else "fixed", dist="soft" if layer == "sliding" else "coherent",
                seed=seed)


def generate(batch, ctx, heads, layer, seed, q_len=1, spread="fixed", dist="normal", page=R.PAGE,
             kv_scale=R.K_SCALE, device="cuda", layout="a"):
    if layout == "a":
        return R.generate_input(batch=batch, ctx=ctx, heads=heads, layer=layer, seed=seed, q_len=q_len, spread=spread,
                                dist=dist, page=page, kv_scale=kv_scale, device=device)
    assert layout == "b"
    # verbatim copy of reference.generate_input except the marked line
    gen = torch.Generator(device=device).manual_seed(seed)
    hq, hkv = R.HEADS[heads]
    seq_lens = R._lengths(gen, batch, ctx, spread, device)
    pages_per = (seq_lens + q_len + page - 1) // page
    longest = R._longest(ctx, spread)
    max_pages = (longest + q_len + page - 1) // page
    total = batch * max_pages
    perm = torch.randperm(total, generator=gen, device=device).to(torch.int32)
    perm = torch.arange(total, device=device, dtype=torch.int32)          # <<< layout b: contiguous rows per request
    page_table = torch.full((batch, max_pages), -1, dtype=torch.int32, device=device)
    offsets = torch.cumsum(pages_per, 0) - pages_per
    for b in range(batch):
        n, o = int(pages_per[b]), int(offsets[b])
        page_table[b, :n] = perm[o:o + n]
    shape = (total, page, hkv, R.HEAD_DIM)
    k_cache, v_cache = R._fill_cache(gen, shape, device, kv_scale, seed, dist, layer)
    q = (2 * torch.randn((batch, q_len, hq, R.HEAD_DIM), generator=gen, device=device)).to(torch.bfloat16)
    if dist == "coherent":
        R._coherent_tail(v_cache, k_cache, q, seq_lens, page_table, layer, seed, page, kv_scale)
    assert dist != "edges"
    k_new = (2 * torch.randn((batch, q_len, hkv, R.HEAD_DIM), generator=gen, device=device)).to(torch.bfloat16)
    v_new = torch.randn((batch, q_len, hkv, R.HEAD_DIM), generator=gen, device=device).to(torch.bfloat16)
    gate = torch.randn((batch, q_len, hq * R.HEAD_DIM), generator=gen, device=device).to(torch.bfloat16)
    qkv = torch.cat([q.flatten(2), k_new.flatten(2), v_new.flatten(2), gate], -1)
    positions = (seq_lens[:, None] + torch.arange(q_len, device=device)).reshape(-1)
    pos = positions.view(batch, q_len)
    cache_loc = (torch.gather(page_table.long(), 1, pos // page) * page + pos % page).reshape(-1)
    cache_seqlens = (seq_lens + q_len).to(torch.int32)
    cu_seqlens_q = torch.arange(0, batch * q_len + 1, q_len, dtype=torch.int32, device=device)
    return {
        "qkv": qkv, "positions": positions, "cache_loc": cache_loc, "cache_seqlens": cache_seqlens,
        "cu_seqlens_q": cu_seqlens_q,
        "scheduler_metadata": R._fa3_scheduler_metadata(cache_seqlens, cu_seqlens_q, hq, hkv, page, q_len, layer),
        "k_cache": k_cache, "v_cache": v_cache,
        "k_scale": torch.tensor(kv_scale, dtype=torch.float32, device=device),
        "v_scale": torch.tensor(kv_scale, dtype=torch.float32, device=device),
        "page_table": page_table, "seq_lens": seq_lens.to(torch.int32),
        "config": {"batch": batch, "q_len": q_len, "num_q_heads": hq, "num_kv_heads": hkv, "head_dim": R.HEAD_DIM,
                   "page_size": page, "window": R.SLIDING_WINDOW if layer == "sliding" else 0,
                   "rope_theta": R.ROPE_THETA if layer == "sliding" else 0.0, "qk_scale_factor": R.QK_SCALE_FACTOR,
                   "sm_scale": R.SM_SCALE, "kv_scale": kv_scale},
    }


def load_impls(names):
    """name -> callable(data). tierA_a8 = tierA.py's module with TIERA_LEAN8S = False (same compiled extension)."""
    import importlib.util
    mods, out = {}, {}

    def mod(fname):
        if fname not in mods:
            spec = importlib.util.spec_from_file_location(fname.replace(".py", "_impl"), os.path.join(HERE, fname))
            m = importlib.util.module_from_spec(spec)
            spec.loader.exec_module(m)
            mods[fname] = m
        return mods[fname]

    for n in names:
        if n == "baseline":
            out[n] = mod("baseline.py").kernel_fn
        elif n == "final":
            out[n] = mod("final.py").kernel_fn
        elif n == "tierA":
            m = mod("tierA.py")
            out[n] = (lambda m: (lambda data: (setattr(m, "TIERA_LEAN8S", True), m.kernel_fn(data))[1]))(m)
        elif n == "tierA_a8":
            m = mod("tierA.py")
            out[n] = (lambda m: (lambda data: (setattr(m, "TIERA_LEAN8S", False), m.kernel_fn(data))[1]))(m)
        else:
            raise ValueError(n)
    return out, mods


SHAPES = [(b, l) for b in (1, 2, 4, 8, 16, 32) for l in ("sliding", "full")]


def parse_shapes(s):
    if s == "all":
        return SHAPES
    res = []
    for tok in s.split(","):
        res.append((int(tok[:-1]), {"s": "sliding", "f": "full"}[tok[-1]]))
    return res
