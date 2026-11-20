"""Sweep Marlin MoE launch configs (RIG_MARLIN_* env overrides) at Muse Spark per-rank shapes.

Needs the experimental tree (rig/exp-tree) whose launcher reads the overrides. Inside okc-serve:
    PYTHONPATH=/work/serving/rig/exp-tree/python \
        python /work/serving/rig/bench/marlin_cfg_sweep.py --tokens 8,32 --skews 0,0.7 --reps 150

Reuses moe_bench.py (layer, routing, stage closures, capture, cold-L2 graph timing). For every
(T, skew) all configs' graphs (full `_forward_marlin`, gemm1, gemm2) are captured and timed in one
interleaved pass, and every config's eager `_forward_marlin` output is compared with the default's.

Config spec: "default" or '.'-separated tokens, each optionally scoped to one GEMM with "g1:"
(gate/up, prob_n 8192) or "g2:" (down, prob_n 4096):
    tk<K>tn<N>   thread_k / thread_n (num_threads from the instantiated kernel)
    regfix       stock heuristic with a 256 KiB (64K x 4 B) register file instead of 255 KiB
    bps<B>       blocks per SM            sms<S>   SMs' worth of CTAs          grid<G>   grid size
    gridunits    grid = valid moe blocks * n_tiles (one full-K column per CTA, no split-K)
    gridcols<C>  fewest CTAs <= C that each own whole K columns (no split-K)
    gridfit<C>   gridcols<C> only if that keeps >= 95% of C CTAs, else default grid; C may be "auto"
"""

import argparse
import json
import os
import re
import sys

import torch

sys.path.insert(0, "/work/serving/rig/bench")
import moe_bench as B  # noqa: E402

GEMM_N = {"g1": 8192, "g2": 4096}
DEFAULT_TN = 128


def parse_cfg(spec, valid_blocks, block_m):
    """Spec string -> {env suffix: value}; None when not applicable at this T."""
    env = {}
    if spec == "default":
        return env
    toks = spec.split(".")
    tn_by_scope = {}
    for tok in toks:
        scope, _, body = tok.rpartition(":")
        m = re.fullmatch(r"tk(\d+)tn(\d+)", body)
        if m:
            tn_by_scope[scope] = int(m.group(2))
    for tok in toks:
        scope, _, body = tok.rpartition(":")
        sfx = f"_N{GEMM_N[scope]}" if scope else ""
        if m := re.fullmatch(r"tk(\d+)tn(\d+)", body):
            env["THREAD_K" + sfx], env["THREAD_N" + sfx] = int(m.group(1)), int(m.group(2))
        elif m := re.fullmatch(r"bps(\d+)", body):
            env["BLOCKS_PER_SM" + sfx] = int(m.group(1))
        elif m := re.fullmatch(r"sms(\d+)", body):
            env["SMS" + sfx] = int(m.group(1))
        elif m := re.fullmatch(r"grid(\d+)", body):
            env["GRID" + sfx] = int(m.group(1))
        elif body == "gridunits":
            for g in ([scope] if scope else ["g1", "g2"]):
                tn = tn_by_scope.get(g, tn_by_scope.get("", DEFAULT_TN))
                env[f"GRID_N{GEMM_N[g]}"] = valid_blocks * GEMM_N[g] // tn
        elif body == "regfix":
            env["REGFILE_BYTES" + sfx] = 256 * 1024
        elif m := re.fullmatch(r"grid(cols|fit)(\d+|auto)", body):
            # Whole columns per CTA (no split-K) within a capacity of <cap> CTAs;
            # "fit" only when that grid keeps >= 95% of the capacity, else the default grid.
            # "auto" capacity = 132 SMs x the CTAs/SM this config ends up with for 64x128 tiles.
            if m.group(2) == "auto":
                bps = env.get("BLOCKS_PER_SM" + sfx) or (4 if any(t.endswith("regfix") for t in toks) and block_m == 8 else 3)
                cap = 132 * bps
            else:
                cap = int(m.group(2))
            for g in ([scope] if scope else ["g1", "g2"]):
                tn = tn_by_scope.get(g, tn_by_scope.get("", DEFAULT_TN))
                units = valid_blocks * GEMM_N[g] // tn
                cols_per_cta = -(-units // cap)
                grid = -(-units // cols_per_cta)
                if m.group(1) == "cols" or grid >= 0.95 * cap:
                    env[f"GRID_N{GEMM_N[g]}"] = grid
        else:
            raise ValueError(f"bad token {tok!r} in {spec!r}")
    return env


def init_pre_weight(pre, zero=False):
    """moe_bench.build_layer leaves the pre-expert RMSNorm weight as torch.empty (zeros in practice),
    which makes every GEMM input and output exactly zero; give it the same ramp as the post norm."""
    with torch.no_grad():
        if zero:
            pre.weight.zero_()
        else:
            pre.weight.copy_(torch.linspace(0.5, 1.5, pre.weight.numel(), device=pre.weight.device))


def set_env(env):
    for k in [k for k in os.environ if k.startswith("RIG_MARLIN_")]:
        del os.environ[k]
    for k, v in env.items():
        os.environ["RIG_MARLIN_" + k] = str(v)


def run_point(layer, post, pre, tokens, skew, specs, args):
    gen = torch.Generator().manual_seed(args.seed * 7919 + tokens * 31 + int(skew * 1000))
    x = torch.randn((tokens, args.hidden), device="cuda", dtype=torch.bfloat16) / 20
    if args.x_heavy:  # wide dynamic range: makes fp32 summation-order differences visible in bf16
        x = (x.float() * torch.exp(2.0 * torch.randn_like(x, dtype=torch.float32))).to(torch.bfloat16)
    ids = B.make_routes(tokens, 8, 256, skew, gen)
    weights = torch.rand((tokens, 8), device="cuda") + 0.1
    local_routes = int((ids < 32).sum())
    distinct = int(torch.unique(ids[ids < 32]).numel())

    def full():
        return layer._forward_marlin(x, weights, ids, post, pre_expert_norm=pre)

    set_env({})
    ref = full().clone()
    st, stages = B.stage_fns(layer, x, weights, ids, post, pre)
    fns = dict(stages)
    for name in ("prenorm", "align", "gemm1", "silu"):  # fill every stage input with real data
        g, _ = B.capture(fns[name])
        g.replay()
    torch.cuda.synchronize()
    eids = st.eids[: int(st.npad.view(-1)[0]) // st.block_size_m]
    valid_blocks = int((eids >= 0).sum())
    active = (st.local.view(-1) >= 0).nonzero().view(-1)  # route rows this rank computes

    def gemm_outs():
        g1 = fns["gemm1"]()[active].clone()  # cache2 (gemm2 input) stays the default's silu output
        g2 = fns["gemm2"]().view(-1, args.hidden)[active].clone()
        return g1, g2

    ref_g1, ref_g2 = gemm_outs()

    def cmp(a, b):
        return bool(torch.equal(a, b)), float((a.float() - b.float()).abs().max()), int((a != b).sum())

    graphs, rows = [], []
    for spec in specs:
        env = parse_cfg(spec, valid_blocks, st.block_size_m)
        set_env(env)
        try:
            out = full()
            g1, g2 = gemm_outs()
            torch.cuda.synchronize()
            row = {
                "spec": spec,
                "env": env,
                "finite": bool(torch.isfinite(out).all() and torch.isfinite(g1).all() and torch.isfinite(g2).all()),
            }
            for name, a, b in (("out", out, ref), ("g1", g1, ref_g1), ("g2", g2, ref_g2)):
                row[f"{name}_bitwise"], row[f"{name}_maxdiff"], row[f"{name}_ndiff"] = cmp(a, b)
            gs = [B.capture(full)[0], B.capture(fns["gemm1"])[0], B.capture(fns["gemm2"])[0]]
        except Exception as e:  # invalid / non-resident config: record and skip
            torch.cuda.synchronize()
            rows.append({"spec": spec, "env": env, "error": str(e).splitlines()[-1][:300]})
            continue
        graphs.extend(gs)
        rows.append(row)
    set_env({})
    t = B.time_graphs(graphs, args.reps, args.fixed)
    i = 0
    for row in rows:
        if "error" in row:
            continue
        row["full"], row["gemm1"], row["gemm2"] = t[i], t[i + 1], t[i + 2]
        i += 3
    meta = dict(T=tokens, skew=skew, local_routes=local_routes, distinct_local_experts=distinct,
                block_m=st.block_size_m, valid_blocks=valid_blocks,
                out_absmax=float(ref.float().abs().max()), g1_absmax=float(ref_g1.float().abs().max()),
                g2_absmax=float(ref_g2.float().abs().max()), out_frac_nonzero=float((ref != 0).float().mean()))
    del graphs
    torch.cuda.synchronize()
    return meta, rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--tokens", default="8,16,32,64,128,256")
    ap.add_argument("--skews", default="0,0.7")
    ap.add_argument("--reps", type=int, default=150)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--hidden", type=int, default=4096)
    ap.add_argument("--x-heavy", action="store_true", help="heavy-tailed activations (numerics check)")
    ap.add_argument(
        "--zero-pre-weight", action="store_true",
        help="keep moe_bench's pre-norm weight as built (torch.empty; zero here -> all-zero GEMM inputs)",
    )
    ap.add_argument("--configs", required=True, help="';'-separated config specs")
    ap.add_argument("--out", required=True, help="JSON lines output")
    args = ap.parse_args()
    specs = [s.strip() for s in args.configs.split(";") if s.strip()]
    if "default" not in specs:
        specs.insert(0, "default")

    B.hold_gpu_lock()
    import sglang

    print("sglang from", sglang.__file__, "| device", torch.cuda.get_device_name(0), flush=True)
    layer, post, pre = B.build_layer(32, 256, args.hidden, 4096, torch.bfloat16, args.seed)
    init_pre_weight(pre, zero=args.zero_pre_weight)
    with torch.inference_mode():
        args.fixed = B.fixed_cost(args.reps)
        print(f"graph fixed cost {args.fixed:.1f} us (subtracted)", flush=True)
        with open(args.out, "a") as f:
            for skew in [float(s) for s in args.skews.split(",")]:
                for tokens in [int(t) for t in args.tokens.split(",")]:
                    meta, rows = run_point(layer, post, pre, tokens, skew, specs, args)
                    f.write(json.dumps({"meta": meta, "rows": rows}) + "\n")
                    f.flush()
                    d = next(r for r in rows if r["spec"] == "default")
                    print(f"== T={tokens} skew={skew} {meta}", flush=True)
                    for r in rows:
                        if "error" in r:
                            print(f"  {r['spec']:38s} ERROR {r['error']}", flush=True)
                            continue
                        print(
                            f"  {r['spec']:38s} full {r['full']:7.1f} ({100 * (r['full'] / d['full'] - 1):+5.1f}%)"
                            f"  gemm1 {r['gemm1']:7.1f} ({100 * (r['gemm1'] / d['gemm1'] - 1):+5.1f}%)"
                            f"  gemm2 {r['gemm2']:7.1f} ({100 * (r['gemm2'] / d['gemm2'] - 1):+5.1f}%)"
                            f"  out bitwise={r['out_bitwise']} maxdiff={r['out_maxdiff']:.3g}"
                            f" | g1 ndiff={r['g1_ndiff']} maxdiff={r['g1_maxdiff']:.3g}"
                            f" | g2 ndiff={r['g2_ndiff']} maxdiff={r['g2_maxdiff']:.3g} finite={r['finite']}",
                            flush=True,
                        )


if __name__ == "__main__":
    main()
