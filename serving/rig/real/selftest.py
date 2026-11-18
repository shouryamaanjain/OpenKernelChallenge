"""Unit-level correctness check of the pager, run inside the server process after load
(RIG_SELFTEST='{"fp4_layer":30,"bf16_layer":0,"tokens":[1,64,512]}').

For one NVFP4 layer and one BF16 layer of the real checkpoint:
  1. bytes: for every EP8 rank r, build the STOCK experts module of that rank
     (num_local_experts=32, local_expert_offset=32r), load its checkpoint slice exactly as
     _copy_expert_stack does, run the stock post-load processing; page the same 32 experts
     into the shared slots and compare every processed tensor bit for bit.
  2. forward: random input at unit RMS, routed by the layer's real router; the paged module
     (wave loop) vs the sum over ranks of the stock rank modules (what EP8 + all-reduce
     computes) -> expected bit-identical;
  3. float64 reference from dequantized checkpoint weights (independent of SGLang kernels),
     relative error of both paths.
Results go to the log and to rig/real/logs/selftest-<time>.json.
"""

from __future__ import annotations

import gc
import json
import os
import time

import torch
import torch.nn.functional as F

import pager as P

E2M1 = [0.0, 0.5, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, -0.0, -0.5, -1.0, -1.5, -2.0, -3.0, -4.0, -6.0]


def _ckpt_slice(pg, L, n, lo, hi, dev):
    path, off, dt, shape, nb = pg.index.tensor(pg._name(L, n))
    per = nb // shape[0]
    with open(path, "rb") as f:
        f.seek(off + lo * per)
        buf = bytearray(f.read((hi - lo) * per))
    return torch.frombuffer(buf, dtype=dt).reshape(hi - lo, *shape[1:]).to(dev)


def _build_ref(kind, moe, L, r, pg):
    import sitecustomize

    dev = pg.device
    sitecustomize.BYPASS[0] = True
    prev_dtype = torch.get_default_dtype()
    torch.set_default_dtype(torch.bfloat16)  # the model is built under set_default_torch_dtype(bf16)
    try:
        with torch.device(dev):
            if kind == "fp4":
                from sglang.srt.layers.muse_spark.muse_spark_fp4_moe import MuseSpark1xFp4Experts

                ref = MuseSpark1xFp4Experts(
                    num_experts=256, num_local_experts=32, local_expert_offset=32 * r,
                    hidden_size=4096, intermediate_size=4096, top_k=8,
                    quant_config=moe.experts.quant_config,
                )
                names = P.FP4_BIG + P.FP4_SMALL
            else:
                from sglang.srt.layers.muse_spark.muse_spark_bf16_moe import MuseSpark1xBf16Experts

                ref = MuseSpark1xBf16Experts(
                    num_experts=256, num_local_experts=32, local_expert_offset=32 * r,
                    expert_hidden_size=4096, intermediate_size=4096, top_k=8,
                )
                names = P.BF16_BIG
    finally:
        sitecustomize.BYPASS[0] = False
        torch.set_default_dtype(prev_dtype)
    for n in names:  # == _copy_expert_stack: narrow the 256-stack to this rank, copy
        getattr(ref, n).data.copy_(_ckpt_slice(pg, L, n, 32 * r, 32 * r + 32, dev))
    if kind == "fp4":
        ref.quant_method.process_weights_after_loading(ref)
    else:
        ref.prepare_trtllm_weights(moe.experts.post_expert_norm)
    return ref


def _bytes_equal(a, b):
    a, b = a.detach(), b.detach()
    if a.shape != b.shape or a.dtype != b.dtype:
        return False
    return torch.equal(a.contiguous().view(torch.uint8), b.contiguous().view(torch.uint8))


def _deq_fp4(packed, scale, s2):
    lut = torch.tensor(E2M1, dtype=torch.float64, device=packed.device)
    lo = (packed & 0xF).long()
    hi = (packed >> 4).long()
    vals = torch.stack([lut[lo], lut[hi]], dim=-1).reshape(packed.shape[0], -1)
    return vals * scale.to(torch.float64).repeat_interleave(16, dim=1) * s2


def _float_ref(kind, moe, L, pg, h_in, scores, ids):
    """float64: sum_k score * postnorm(W2 (silu(W1 h) * (W3 h)))."""
    dev = pg.device
    post = moe.experts.post_expert_norm
    w_eff = post._get_effective_weight().to(torch.float64)
    eps = float(post.eps)
    T = h_in.shape[0]
    h = h_in.to(torch.float64)
    out = torch.zeros(T, 4096, dtype=torch.float64, device=dev)
    for e in torch.unique(ids).tolist():
        tok, slot = (ids == e).nonzero(as_tuple=True)
        if kind == "fp4":
            gu = _ckpt_slice(pg, L, "gate_up_proj", e, e + 1, dev)[0]
            gus = _ckpt_slice(pg, L, "gate_up_proj_weight_scale", e, e + 1, dev)[0]
            gs2 = pg.small[(L, "gate_up_proj_weight_scale_2")][e].to(torch.float64)
            dn = _ckpt_slice(pg, L, "down_proj", e, e + 1, dev)[0]
            dns = _ckpt_slice(pg, L, "down_proj_weight_scale", e, e + 1, dev)[0]
            ds2 = float(pg.small[(L, "down_proj_weight_scale_2")][e])
            w1 = _deq_fp4(gu[:4096], gus[:4096], float(gs2[0]))
            w3 = _deq_fp4(gu[4096:], gus[4096:], float(gs2[1]))
            w2 = _deq_fp4(dn, dns, ds2)
        else:
            gu = _ckpt_slice(pg, L, "gate_up_proj", e, e + 1, dev)[0].to(torch.float64)
            w1, w3 = gu[:4096], gu[4096:]
            w2 = _ckpt_slice(pg, L, "down_proj", e, e + 1, dev)[0].to(torch.float64)
        x = h[tok]
        y = (F.silu(x @ w1.T) * (x @ w3.T)) @ w2.T
        z = w_eff * y
        yn = z * torch.rsqrt(z.pow(2).mean(-1, keepdim=True) + eps)
        out.index_add_(0, tok, yn * scores[tok, slot].to(torch.float64).unsqueeze(-1))
    return out


def _rel(a, b):
    a = a.to(torch.float64)
    b = b.to(torch.float64)
    return float((a - b).norm() / b.norm()), float((a - b).abs().max())


@torch.no_grad()
def check_layer(model, pg, L, tokens, results, skew_tokens=0):
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    moe = model.model.language_model.layers[L].mlp
    kind = moe.experts._rig_paged
    dev = pg.device
    post = moe.experts.post_expert_norm
    t0 = time.time()
    refs = []
    byte_ok = True
    for r in range(P.NUM_RANKS):
        ref = _build_ref(kind, moe, L, r, pg)
        pg.page_in(kind, L, r, list(range(32 * r, 32 * r + 32)))
        names = P.FP4_PROCESSED if kind == "fp4" else P.BF16_BIG
        slots = pg.fp4_processed if kind == "fp4" else pg.bf16_slots
        for n in names:
            ok = _bytes_equal(slots[n], getattr(ref, n))
            byte_ok &= ok
            if not ok:
                P.log(f"selftest L{L} rank {r} tensor {n}: BYTES DIFFER")
        refs.append(ref)
        if kind == "bf16":  # 3.2 GB each; rebuild per forward instead of keeping 8
            refs[-1] = None
            del ref
            gc.collect()  # param.weight_loader is a bound method: module <-> param cycle
            torch.cuda.empty_cache()
    results.append({"layer": L, "kind": kind, "check": "page-in bytes == stock EP8 rank post-load bytes (all 8 ranks x 32 experts)", "ok": bool(byte_ok), "s": round(time.time() - t0, 1)})
    P.log(f"selftest {results[-1]}")
    for T in tokens:
        g = torch.Generator(device=dev).manual_seed(1234 + T)
        x = torch.randn(T, 8192, device=dev, dtype=torch.float32, generator=g).to(torch.bfloat16)
        logits = moe.gate(x.float())
        scores, ids, _ = moe._routing_op()(None, logits, moe.top_k, True, want_packed=True)
        expert_input = bf16_gemm_dispatch(x, moe.pre_expert_proj.weight, None)
        if kind == "fp4":
            args = (expert_input, scores, ids, post)
            kw = {"pre_expert_norm": moe.pre_expert_norm}
            h_float_in = moe.pre_expert_norm(expert_input)
        else:
            normed = moe.pre_expert_norm(expert_input)
            args = (normed, scores, ids, post)
            kw = {}
            h_float_in = normed
        paged = moe.experts(*args, **kw)
        acc = None
        ranks = sorted(set((torch.unique(ids) // 32).tolist()))
        for r in ranks:
            ref = refs[r] if refs[r] is not None else _build_ref(kind, moe, L, r, pg)
            out = ref(*args, **kw)
            acc = out.float() if acc is None else acc + out.float()
            if refs[r] is None:
                del ref
                gc.collect()
                torch.cuda.empty_cache()
        stock = acc.to(paged.dtype)
        fref = _float_ref(kind, moe, L, pg, h_float_in, scores, ids)
        n_diff = int((paged != stock).sum())
        res = {
            "layer": L, "kind": kind, "tokens": T, "ranks_touched": len(ranks),
            "paged_vs_stock_ep8": {"bit_identical": n_diff == 0, "elements_differing": n_diff,
                                   "max_abs": float((paged.float() - stock.float()).abs().max())},
            "paged_vs_float64": dict(zip(("rel_fro", "max_abs"), _rel(paged, fref))),
            "stock_vs_float64": dict(zip(("rel_fro", "max_abs"), _rel(stock, fref))),
            "output_rms": float(paged.float().pow(2).mean().sqrt()),
            "frac_exact_zero": float((paged == 0).float().mean()),
            "input_rms_after_prenorm": float(h_float_in.float().pow(2).mean().sqrt()),
        }
        results.append(res)
        P.log(f"selftest {res}")
    if kind == "fp4" and skew_tokens:
        check_repeat(moe, L, pg, refs, skew_tokens, results)
    del refs
    ref = None
    gc.collect()
    torch.cuda.empty_cache()


@torch.no_grad()
def check_repeat(moe, L, pg, refs, T, results):
    """Run-to-run reproducibility with one expert above the Marlin block size (real prompts
    route ~100 of 156 tokens to a few popular experts): stock rank module twice, pager twice."""
    from sglang.srt.layers.quantization.unquant import bf16_gemm_dispatch

    dev = pg.device
    post = moe.experts.post_expert_norm
    g = torch.Generator(device=dev).manual_seed(77)
    x = torch.randn(T, 8192, device=dev, dtype=torch.float32, generator=g).to(torch.bfloat16)
    scores, ids, _ = moe._routing_op()(None, moe.gate(x.float()), moe.top_k, True, want_packed=True)
    hot = 7
    ids = ids.clone()
    for t in range(int(T * 0.75)):  # force expert 7 into 3/4 of the tokens (last slot)
        if hot not in ids[t].tolist():
            ids[t, -1] = hot
    expert_input = bf16_gemm_dispatch(x, moe.pre_expert_proj.weight, None)
    args, kw = (expert_input, scores, ids, post), {"pre_expert_norm": moe.pre_expert_norm}
    ref = refs[hot // 32]
    s1, s2 = ref(*args, **kw), ref(*args, **kw)
    p1, p2 = moe.experts(*args, **kw), moe.experts(*args, **kw)
    hot_rows = (ids == hot).any(-1)

    def cmp(a, b):
        d = a != b
        rows = d.any(-1)
        return {"elements_differing": int(d.sum()), "rows_differing": int(rows.sum()),
                "rows_differing_not_routed_to_hot": int((rows & ~hot_rows).sum())}

    # stock rank module output of rank 0 alone vs the paged sum is not comparable; compare the
    # paged sum against itself and the stock module against itself.
    res = {"layer": L, "check": f"repeatability, T={T}, expert {hot} gets {int(hot_rows.sum())} routes (block size {48 if T * 8 / 32 <= 43 else 64})",
           "stock_rank_module_twice": cmp(s1, s2), "paged_twice": cmp(p1, p2)}
    results.append(res)
    P.log(f"selftest {res}")


def run(model, pg, cfg_json):
    cfg = json.loads(cfg_json)
    results = []
    t0 = time.time()
    for L in (cfg.get("fp4_layer", 30), cfg.get("bf16_layer", 0)):
        if L is None:
            continue
        check_layer(model, pg, L, cfg.get("tokens", [1, 64, 512]), results, cfg.get("skew_tokens", 0))
    pg.stats.reset()
    out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "logs", f"selftest-{time.strftime('%m%d-%H%M%S')}.json")
    with open(out, "w") as f:
        json.dump({"cfg": cfg, "results": results, "wall_s": round(time.time() - t0, 1)}, f, indent=1)
    P.log(f"selftest done in {time.time() - t0:.0f}s -> {out}")
    if cfg.get("exit"):
        os._exit(0)
