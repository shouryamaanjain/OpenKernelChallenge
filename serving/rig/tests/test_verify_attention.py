"""The fused verify attention op against SGLang's own verify chain, as the Muse model and the FA3 backend call it.

Run inside okc-serve (judge image):
    cd /tmp && PYTHONPATH=/work/serving/wt-next/python python /work/serving/rig/tests/test_verify_attention.py [--batches 1,2,4]
Per batch size and layer type (sliding window 2048 with RoPE, full without), mixed context lengths, scattered
page-size-1 page tables as wide as the server's (131072), optional padding requests (graph buckets):
  stock = FusedQKNorm (Triton) -> k / v rows cast to e4m3 into the cache (set_kv_buffer) -> q cast to e4m3 ->
          sgl_kernel FA3 flash_attn_with_kvcache with the backend's arguments -> FusedRMSNormGate
  new   = muse_spark_verify_attention
Checks: the whole K and V caches are byte-identical afterwards (so the new rows match and nothing else is
touched; row 0 excluded when padding requests write it), the output is finite and close to stock's (relative L2;
the two differ by fp32 summation order and P rounding ties only), two runs are bit-identical, and a CUDA graph
captured once replays correctly after every input buffer changed in place.
"""

import argparse
import sys

import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

HQ, HKV, D, L = 16, 2, 64, 8
WIDTH = 131072
EPS = 1e-5
SCALING = D**-0.5 * 5.4730064863875
ROWS = 1 << 20


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--batches", default="1,2,3,4,5,7,8,12,16,24,32")
    ap.add_argument("--seed", type=int, default=0)
    # Two trees on the same inputs: --dump with one, --check with the other; the op's outputs (direct call and graph
    # replay) of every case must then be BIT-IDENTICAL (for kernel edits that must not change a result).
    ap.add_argument("--dump", default=None)
    ap.add_argument("--check", default=None)
    args = ap.parse_args()
    saved = {}
    B.hold_gpu_lock()
    from sgl_kernel.flash_attn import flash_attn_with_kvcache

    from sglang.kernels.ops.attention import muse_spark_verify_attention as VA
    from sglang.kernels.ops.attention.muse_spark_qk_norm_rope_store import FusedQKNorm
    from sglang.kernels.ops.layernorm.muse_spark_norm_gate import FusedRMSNormGate
    from sglang.srt.layers.muse_spark.muse_spark_layers import MuseSpark1xRMSNorm
    from sglang.srt.layers.rotary_embedding import get_rope

    dev = torch.device("cuda", 0)
    e4 = torch.float8_e4m3fn
    g = torch.Generator(device=dev).manual_seed(args.seed)
    rope = get_rope(D, rotary_dim=D, max_position=WIDTH, base=10000.0, is_neox_style=False, dtype=torch.float32)
    cos_sin = rope.cos_sin_cache.to(dev).contiguous()
    qk_norm = FusedQKNorm(head_dim=D, num_q_heads=HQ, num_kv_heads=HKV, eps=EPS)
    norm_gate = FusedRMSNormGate(MuseSpark1xRMSNorm(D, eps=EPS, has_weight=False).to(dev), True, D)

    def rand(*shape):
        return torch.randn(*shape, generator=g, device=dev)

    # caches: unit-RMS keys and bf16-like values, quantised as the server stores them
    k_base = rand(ROWS, HKV, D).to(torch.bfloat16).to(e4)
    v_base = rand(ROWS, HKV, D).to(torch.bfloat16).to(e4)

    def make_inputs(batch, pad, sliding):
        real = batch - pad
        lens = torch.randint(2000, 131000 - L, (real,), generator=g, device=dev)
        if real >= 2:
            lens[0] = 1500  # shorter than the window
            lens[1] = 130000
        lens = torch.cat([lens, torch.ones(pad, dtype=lens.dtype, device=dev)])
        table = torch.randint(1, ROWS - 8 * 64, (batch, WIDTH), generator=g, device=dev, dtype=torch.int32)
        loc = torch.zeros(batch * L, dtype=torch.int64, device=dev)
        for b in range(real):
            new = ROWS - 8 * 64 + b * L + torch.arange(L, device=dev)
            loc[b * L : (b + 1) * L] = new
            table[b, int(lens[b]) : int(lens[b]) + L] = new.to(torch.int32)
        if pad:
            table[real:] = 0
        positions = (lens[:, None] + torch.arange(L, device=dev)[None, :]).reshape(-1).to(torch.int64)
        positions[real * L :] = 0
        qkv = (rand(batch * L, (2 * HQ + 2 * HKV) * D) * 1.5).to(torch.bfloat16)
        seqlens = (lens + L).to(torch.int32)
        return dict(qkv=qkv, positions=positions, seqlens=seqlens, table=table, loc=loc, real=real)

    def stock(inp, sliding, kc, vc):
        qkv, T = inp["qkv"], inp["qkv"].shape[0]
        if sliding:
            q, k = qk_norm(qkv, inp["positions"], cos_sin, kv_store=None)
        else:
            q, k = qk_norm(qkv, kv_store=None)
        v = qkv[:, (HQ + HKV) * D : (HQ + 2 * HKV) * D]
        gate = qkv[:, (HQ + 2 * HKV) * D :]
        kc[inp["loc"]] = k.reshape(T, HKV, D).to(e4)
        vc[inp["loc"]] = v.reshape(T, HKV, D).to(e4)
        batch = inp["seqlens"].shape[0]
        out = flash_attn_with_kvcache(
            q=q.to(e4).contiguous().view(-1, HQ, D),
            k_cache=kc.view(-1, 1, HKV, D),
            v_cache=vc.view(-1, 1, HKV, D),
            page_table=inp["table"],
            cache_seqlens=inp["seqlens"],
            cu_seqlens_q=torch.arange(0, batch * L + 1, L, dtype=torch.int32, device=dev),
            cu_seqlens_k_new=torch.nn.functional.pad(torch.cumsum(inp["seqlens"], dim=0, dtype=torch.int32), (1, 0)),
            max_seqlen_q=L,
            softmax_scale=SCALING,
            causal=True,
            window_size=(2047, 0) if sliding else (-1, -1),
            softcap=0.0,
            return_softmax_lse=False,
            num_splits=0,
            ver=3,
        )
        return norm_gate(out.reshape(T, HQ * D), gate)

    def new(inp, sliding, kc, vc, plan):
        return VA.muse_spark_verify_attention(
            qkv=inp["qkv"], positions=inp["positions"], cos_sin_cache=cos_sin if sliding else None,
            cache_seqlens=inp["seqlens"], page_table=inp["table"], cache_loc=inp["loc"],
            k_cache=kc.view(ROWS, -1), v_cache=vc.view(ROWS, -1), plan=plan,
            window=2048 if sliding else 0, qk_scale=SCALING, eps=EPS)

    ok_all = True
    with torch.inference_mode():
        for batch in [int(x) for x in args.batches.split(",")]:
            for sliding in (True, False):
                pad = 1 if batch >= 3 else 0
                inp = make_inputs(batch, pad, sliding)
                real_tokens = inp["real"] * L
                plan = VA.verify_attention_plan(batch, 2048 if sliding else 0, HKV, WIDTH, dev)
                ks, vs = k_base.clone(), v_base.clone()
                ref = stock(inp, sliding, ks, vs)
                kn, vn = k_base.clone(), v_base.clone()
                out = new(inp, sliding, kn, vn, plan)
                first = 1 if pad else 0
                same_k = torch.equal(kn.view(torch.uint8)[first:], ks.view(torch.uint8)[first:])
                same_v = torch.equal(vn.view(torch.uint8)[first:], vs.view(torch.uint8)[first:])
                o, r = out[:real_tokens].float(), ref[:real_tokens].float()
                rel = float((o - r).norm() / r.norm())
                mx = float((o - r).abs().max())
                finite = bool(torch.isfinite(out.float()).all())
                kn2, vn2 = k_base.clone(), v_base.clone()
                det = torch.equal(new(inp, sliding, kn2, vn2, plan), out)
                # CUDA graph: capture on these buffers, then overwrite every input in place and replay
                kg, vg = k_base.clone(), v_base.clone()
                static = {k: (v.clone() if torch.is_tensor(v) else v) for k, v in inp.items()}
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    gout = new(static, sliding, kg, vg, plan)
                inp2 = make_inputs(batch, pad, sliding)
                for name in ("qkv", "positions", "seqlens", "table", "loc"):
                    static[name].copy_(inp2[name])
                kg.copy_(k_base)
                vg.copy_(v_base)
                graph.replay()
                ks2, vs2 = k_base.clone(), v_base.clone()
                ref2 = stock(inp2, sliding, ks2, vs2)
                g_k = torch.equal(kg.view(torch.uint8)[first:], ks2.view(torch.uint8)[first:])
                g_v = torch.equal(vg.view(torch.uint8)[first:], vs2.view(torch.uint8)[first:])
                g_rel = float((gout[:real_tokens].float() - ref2[:real_tokens].float()).norm() / ref2[:real_tokens].float().norm())
                ok = same_k and same_v and finite and det and g_k and g_v and rel < 2e-2 and g_rel < 2e-2
                # (the caches need no dump: each tree's are byte-identical to stock's above)
                saved[f"B{batch}-{'sliding' if sliding else 'full'}-kernel{plan.kernel}"] = (out.cpu().clone(), gout.cpu().clone())
                ok_all &= ok
                print(f"B{batch:<2d} {'sliding' if sliding else 'full   '} plan {plan.kernel} {plan.num_clusters:2d}x{plan.cluster_size:<2d} "
                      f"lanes {plan.norm_lanes} | caches identical K {same_k} V {same_v} | out rel {rel:.2e} max {mx:.3f} "
                      f"finite {finite} det {det} | graph replay: caches K {g_k} V {g_v} rel {g_rel:.2e} | {'ok' if ok else 'FAIL'}")
                sys.stdout.flush()
                del graph, ks, vs, kn, vn, kn2, vn2, kg, vg, ks2, vs2
    if args.dump:
        import os

        os.makedirs(args.dump, exist_ok=True)
        torch.save(saved, f"{args.dump}/verify_attention_outputs.pt")
        print(f"dumped {len(saved)} cases to {args.dump}")
    if args.check:
        other = torch.load(f"{args.check}/verify_attention_outputs.pt")
        same = [k for k in saved if k in other and all(torch.equal(a, b) for a, b in zip(saved[k], other[k]))]
        diff = [k for k in saved if k not in same]
        kernels = sorted({k.rsplit("-", 1)[1] for k in saved})
        print(f"TREE COMPARE: {len(same)} of {len(saved)} cases bit-identical to the dump ({', '.join(kernels)})"
              + (f"; DIFFERENT: {diff}" if diff else ""))
        ok_all &= not diff and len(saved) == len(other)
    print("RESULT:", "PASS" if ok_all else "FAIL")
    sys.exit(0 if ok_all else 1)


if __name__ == "__main__":
    main()
