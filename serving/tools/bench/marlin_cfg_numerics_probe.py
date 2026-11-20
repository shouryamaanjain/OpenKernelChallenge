"""Positive controls for the bitwise comparison in marlin_cfg_sweep.py.

Run inside okc-serve with PYTHONPATH=/work/serving/rig/exp-tree/python. Compares raw gemm1 / gemm2
outputs (active route rows) of several launch configs against the default, plus two controls that
must differ: a 1-ulp input perturbation, and the same config re-run (must be equal).
"""

import os
import sys

import torch

sys.path.insert(0, "/work/serving/rig/bench")
import marlin_cfg_sweep as S  # noqa: E402
import moe_bench as B  # noqa: E402


def main():
    B.hold_gpu_lock()
    layer, post, pre = B.build_layer(32, 256, 4096, 4096, torch.bfloat16, 0)
    S.init_pre_weight(pre, zero="--zero-pre-weight" in sys.argv)
    with torch.inference_mode():
        for tokens, heavy in ((16, False), (16, True), (256, True)):
            gen = torch.Generator().manual_seed(tokens)
            x = torch.randn((tokens, 4096), device="cuda", dtype=torch.bfloat16) / 20
            if heavy:
                x = (x.float() * torch.exp(2.0 * torch.randn_like(x, dtype=torch.float32))).to(torch.bfloat16)
            ids = B.make_routes(tokens, 8, 256, 0.0, gen)
            w = torch.rand((tokens, 8), device="cuda") + 0.1
            st, stages = B.stage_fns(layer, x, w, ids, post, pre)
            fns = dict(stages)
            S.set_env({})
            for n in ("prenorm", "align", "gemm1", "silu"):
                fns[n]()
            torch.cuda.synchronize()
            active = (st.local.view(-1) >= 0).nonzero().view(-1)

            def outs():
                g1 = fns["gemm1"]()[active].clone()
                g2 = fns["gemm2"]().view(-1, 4096)[active].clone()
                return g1, g2

            ref = outs()
            valid_blocks = int((st.eids[: int(st.npad.view(-1)[0]) // st.block_size_m] >= 0).sum())
            print(f"T={tokens} heavy={heavy} block_m={st.block_size_m} valid_blocks={valid_blocks} "
                  f"g1 elems={ref[0].numel()} absmax={float(ref[0].float().abs().max()):.3g} "
                  f"g2 elems={ref[1].numel()} absmax={float(ref[1].float().abs().max()):.3g}")
            for spec in ("default", "regfix", "tk128tn128.bps1", "tk64tn256.bps2", "tk128tn64",
                         "gridcols396", "sms33", "bps1"):
                S.set_env(S.parse_cfg(spec, valid_blocks, st.block_size_m))
                try:
                    got = outs()
                except Exception as e:
                    print(f"  {spec:18s} ERROR {str(e).splitlines()[-1][:120]}")
                    continue
                parts = []
                for name, a, b in (("g1", got[0], ref[0]), ("g2", got[1], ref[1])):
                    parts.append(f"{name} ndiff={int((a != b).sum())} maxdiff={float((a.float() - b.float()).abs().max()):.3g}")
                print(f"  {spec:18s} " + " | ".join(parts))
            S.set_env({})
            # Control: perturb st.h (gemm1 input) by one bf16 ulp in a single element of an active token.
            tok = int(active[0]) // 8
            h_saved = st.h[tok, 0].clone()
            st.h[tok, 0:1] = (st.h[tok, 0:1].view(torch.int16) + 1).view(torch.bfloat16)
            g1p = fns["gemm1"]()[active].clone()
            st.h[tok, 0] = h_saved
            print(f"  control: 1-ulp change of one gemm1 input element -> g1 ndiff={int((g1p != ref[0]).sum())}")


if __name__ == "__main__":
    main()
