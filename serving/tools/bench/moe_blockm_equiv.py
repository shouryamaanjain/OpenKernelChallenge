"""Does the Marlin MoE output depend on moe_block_size? (losslessness check, real activations)

Run inside the okc-serve container with the STOCK tree (no PYTHONPATH), so that forcing a block
size through `_MARLIN_BLOCK_SIZE_M_CANDIDATES` works for every size:
    python /work/serving/rig/bench/moe_blockm_equiv.py
For each token count and routing skew it reports, for the per-route expert outputs
(`_marlin_expert_outputs`, BF16) and the final `_forward_marlin` output:
  - stock vs stock: two calls with the stock block size (stock's own call-to-call variation),
  - stock vs each forced block size: number of differing elements and max abs difference,
  - mean abs error of each against a float64 reference built from the dequantized weights.
"""

import sys

import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

L, G, H = 32, 256, 4096


def reference(layer, h, local):
    """Float64 expert outputs per (token, slot) from the dequantized weights; BF16 intermediates
    are rounded where the kernels round them (after GEMM1 and after SiLU*up)."""
    out = torch.zeros((h.shape[0], local.shape[1], H), dtype=torch.float64, device="cuda")
    hd = h.double()
    for e in torch.unique(local[local >= 0]).tolist():
        rows, slots = (local == e).nonzero(as_tuple=True)
        gu = (hd[rows] @ layer._ref_w13[e].double().T).to(torch.bfloat16).double()
        gate, up = gu.chunk(2, dim=-1)
        act = (torch.nn.functional.silu(gate) * up).to(torch.bfloat16).double()
        out[rows, slots] = act @ layer._ref_w2[e].double().T
    return out


def diff(a, b, mask=None):
    if mask is not None:
        a, b = a[mask], b[mask]
    d = (a.float() - b.float()).abs()
    return int((d > 0).sum()), float(d.max()) if d.numel() else 0.0


def main():
    B.hold_gpu_lock()
    from sglang.srt.layers.muse_spark import muse_spark_fp4_moe as M

    dtype = torch.bfloat16
    layer, post, pre = B.build_layer(L, G, H, H, dtype, seed=1, keep_refs=True)
    gen = torch.Generator().manual_seed(1)
    stock = M._MARLIN_BLOCK_SIZE_M_CANDIDATES
    assert not hasattr(M, "_marlin_block_size_m"), "run with the stock tree"
    with torch.inference_mode():
        for skew in (0.0, 0.7, 1.2):
            for tokens in (8, 32, 64, 128, 256):
                x = torch.randn((tokens, H), device="cuda", dtype=dtype)
                ids = B.make_routes(tokens, 8, G, skew, gen)
                weights = torch.rand((tokens, 8), device="cuda") + 0.1
                h = pre(x)

                def run(cand):
                    M._MARLIN_BLOCK_SIZE_M_CANDIDATES = cand
                    exp, local = layer._marlin_expert_outputs(h, weights, ids)
                    out = layer._forward_marlin(x, weights, ids, post, pre_expert_norm=pre)
                    return exp.clone(), out.clone(), local

                e0, o0, local = run(stock)
                e1, o1, _ = run(stock)
                act = local >= 0
                ref = reference(layer, h, local)
                scale = float(ref[act].abs().mean())
                err = lambda e: float((e[act].double() - ref[act]).abs().mean())  # noqa: E731
                per = torch.bincount(local[act].long(), minlength=L)
                n = int(act.sum()) * H
                print(
                    f"skew={skew} T={tokens:3d} routes={int(act.sum()):3d} max/expert={int(per.max()):3d} "
                    f"|out|~{scale:.2f} elems={n} out_nonzero={bool(o0.abs().sum() > 0)}"
                )
                d_e, m_e = diff(e0, e1, act)
                d_o, m_o = diff(o0, o1)
                print(f"   stock vs stock : routes differ {d_e:6d} max {m_e:.4f} | final differ {d_o:6d} max {m_o:.4f} | ref err {err(e0):.5f}")
                for bm in (8, 16, 32, 64):
                    eb, ob, _ = run((bm,))
                    d_e, m_e = diff(e0, eb, act)
                    d_o, m_o = diff(o0, ob)
                    print(f"   stock vs bm{bm:<2d}  : routes differ {d_e:6d} max {m_e:.4f} | final differ {d_o:6d} max {m_o:.4f} | ref err {err(eb):.5f}")
                sys.stdout.flush()
    M._MARLIN_BLOCK_SIZE_M_CANDIDATES = stock


if __name__ == "__main__":
    main()
