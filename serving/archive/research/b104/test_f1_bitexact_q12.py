"""Batch 41 F1: bit-identity of rms_norm_torch_order against torch's F.rms_norm on the GPU (rig).

    docker exec okc-serve bash -c 'cd /tmp && PYTHONPATH=/work/serving/wt-b/python \
        python /work/serving/research/b41/f1/test_f1_bitexact.py [--real DIR] [--module] [--full]'

Source of the op: the tree's sglang.kernels.ops.layernorm.muse_spark_rms_norm if f1.diff is applied there, else the
research copy of the wrapper pointed at the research .cuh by absolute path (nothing is written to the tree).
Every comparison is on the int16 bit patterns (NaN-safe), and a failure prints the first differing element.

Covers: H 4096 (pre-expert norm) and 8192 (final / embed / input-scaled post-FFN norm); weight None, random
effective weights (bf16 w + 1.0, as zero-centred gamma) and, with --real, the checkpoint's own weights; eps 1e-5
(rms_norm_eps) and 1e-8 (post_norm_eps); every row count 1..256 and 512 .. 32768; rows of 14 magnitude classes
(zeros, bf16 denormals, fp32-denormal squares, 1e-3 .. 3e4, heavy tails, outliers, constant rows, a sum that
overflows fp32, inf and NaN); CUDA-graph capture and replay; repeat-run determinism; the predicate's negatives
(misaligned, non-contiguous, fp32, H not a multiple of 512). --module also checks MuseSpark1xRMSNorm /
MuseSpark1xRMSNormWithInputScale end to end (needs f1.diff applied to the tree on PYTHONPATH).
"""
import argparse
import fcntl
import importlib.util
import json
import os
import sys

import torch
import torch.nn.functional as F

HERE = os.path.dirname(os.path.abspath(__file__))
RESEARCH_WRAPPER = os.path.join(HERE, "tree/python/sglang/kernels/ops/layernorm/muse_spark_rms_norm.py")
RESEARCH_CUH = os.path.join(HERE, "tree/python/sglang/kernels/jit/csrc/muse_spark/rms_norm_torch_order.cuh")
NUM_CLASSES = 14
BASE_ROWS = 4096  # larger inputs repeat a 4096-row block


def hold_gpu_lock(path="/work/.gpu.lock"):
    f = open(path, "w")
    fcntl.flock(f, fcntl.LOCK_EX)
    return f


def load_op():
    try:
        from sglang.kernels.ops.layernorm import muse_spark_rms_norm as mod

        return mod, "tree"
    except ImportError:
        spec = importlib.util.spec_from_file_location("f1_muse_spark_rms_norm", RESEARCH_WRAPPER)
        mod = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(mod)
        mod._CUDA_FILE = RESEARCH_CUH
        return mod, "research copy"


def make_rows(m, h, gen):
    """[m, h] bf16; row r uses magnitude class r % NUM_CLASSES (classes 12/13 are inf / NaN rows)."""
    x = torch.empty(m, h, dtype=torch.float32)
    for r in range(m):
        c = r % NUM_CLASSES
        g = torch.randn(h, generator=gen)
        if c == 0:
            v = g
        elif c == 1:
            v = g * 1e-3
        elif c == 2:
            v = g * 1e3
        elif c == 3:
            v = g * 3e4
        elif c == 4:
            v = g**3
        elif c == 5:  # sparse outliers
            v = torch.zeros(h)
            idx = torch.randint(0, h, (8,), generator=gen)
            v[idx] = g[:8] * 1e3
        elif c == 6:  # zero row: rstd = rsqrt(eps)
            v = torch.zeros(h)
        elif c == 7:  # squares are fp32 denormals
            v = g * 1e-21
        elif c == 8:  # bf16 denormals (below 1.18e-38)
            v = g * 3e-39
        elif c == 9:  # mixed scales in one row
            v = torch.where(torch.rand(h, generator=gen) < 0.5, g * 1e4, g * 1e-4)
        elif c == 10:  # constant row
            v = torch.full((h,), float(g[0]))
        elif c == 11:  # sum of squares overflows fp32 -> rstd 0
            v = g * 1e19
        elif c == 12:
            v = g.clone()
            v[h // 3] = float("inf")
        else:
            v = g.clone()
            v[h // 2] = float("nan")
        x[r] = v
    return x.to(torch.bfloat16).cuda()


def first_diff(a, b):
    ai, bi = a.view(torch.int16), b.view(torch.int16)
    idx = (ai != bi).nonzero()
    if idx.numel() == 0:
        return None
    r, c = idx[0].tolist()
    return (f"{idx.shape[0]} elements differ; first at row {r} (class {(r % BASE_ROWS) % NUM_CLASSES}) col {c}: "
            f"ours {a[r, c].item()!r} (0x{ai[r, c].item() & 0xffff:04x}) torch {b[r, c].item()!r} "
            f"(0x{bi[r, c].item() & 0xffff:04x})")


class Tally:
    def __init__(self):
        self.n = 0
        self.fail = []

    def check(self, label, ours, ref):
        self.n += 1
        d = first_diff(ours, ref)
        if d is not None:
            self.fail.append(f"{label}: {d}")
            print("FAIL", label, d)


def real_weights(root):
    """Effective weights from a checkpoint directory: {label: (tensor, kind)}."""
    from safetensors import safe_open

    index = json.load(open(os.path.join(root, "model.safetensors.index.json")))["weight_map"]
    want = {}
    for key in index:
        if key.endswith("mlp.pre_expert_norm.weight") and "language_model" in key:
            want.setdefault("pre_expert", key)
        elif key == "model.language_model.norm.weight":
            want["final"] = key
        elif key.endswith("post_feedforward_layernorm.weight") and "language_model" in key:
            want.setdefault("post_ffn_scale", key)
    out = {}
    for label, key in want.items():
        with safe_open(os.path.join(root, index[key]), framework="pt", device="cpu") as f:
            w = f.get_tensor(key).to(torch.bfloat16).cuda()
        # MuseSpark1xRMSNorm._get_effective_weight: weight + gain_center in the parameter dtype
        # (pre-expert norm: 1.0; final norm: "zero" -> 0.0; post-FFN norm with input scale: "one").
        gain = {"pre_expert": 1.0, "final": 0.0, "post_ffn_scale": 1.0}[label]
        out[label] = (w + gain, key)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--real", default=None, help="checkpoint dir with model.safetensors.index.json")
    ap.add_argument("--module", action="store_true", help="also test the edited Muse norm modules")
    ap.add_argument("--full", action="store_true", help="every row count 1..256 for every weight/eps case")
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args()
    lock = hold_gpu_lock()  # noqa: F841
    mod, source = load_op()
    print(f"op from: {source}; torch {torch.__version__}; device {torch.cuda.get_device_name()}")
    gen = torch.Generator().manual_seed(args.seed)
    t = Tally()

    weights = {}
    for h in (4096, 8192):
        wr = (torch.randn(h, generator=gen) * 0.05).to(torch.bfloat16).cuda() + 1.0
        weights[(h, "none")] = None
        weights[(h, "random")] = wr
    if args.real:
        for label, (w, key) in real_weights(args.real).items():
            weights[(w.shape[0], f"real:{label}")] = w
            print(f"real weight {label}: {key} {tuple(w.shape)}")

    rows_small = list(range(1, 257))
    rows_large = [384, 512, 1000, 2048, 4096, 8192, 16384, 32768]
    for (h, wlabel), w in weights.items():
        for eps in (1e-5, 1e-8):
            rows = rows_small if (args.full or (wlabel == "random" and eps == 1e-5)) else [1, 2, 7, 8, 9, 31, 32, 33,
                                                                                              64, 128, 255, 256]
            for m in rows + rows_large:
                if h == 8192 and m == 32768 and wlabel != "random":
                    continue
                x = make_rows(m, h, gen) if m <= BASE_ROWS else make_rows(BASE_ROWS, h, gen).repeat(
                    m // BASE_ROWS + 1, 1)[:m]
                x = x.contiguous()
                assert mod.can_use_rms_norm_torch_order(x, w) == (m <= getattr(mod, "_MAX_ROWS", 1 << 30))
                ours = mod.rms_norm_torch_order(x, weight=w, eps=eps)
                ref = F.rms_norm(x, (h,), w, eps)
                t.check(f"H {h} w {wlabel} eps {eps:g} M {m}", ours, ref)
        print(f"H {h} weight {wlabel}: done ({t.n} comparisons so far, {len(t.fail)} failures)")

    # input-scaled post-FFN norm: x = w * x in bf16, then the weightless norm (MuseSpark1xRMSNormWithInputScale)
    for (h, wlabel), w in weights.items():
        if w is None or h != 8192:
            continue
        x = make_rows(64, h, gen)
        xs = w * x
        t.check(f"input-scale H {h} w {wlabel}", mod.rms_norm_torch_order(xs, weight=None, eps=1e-8),
                F.rms_norm(xs, (h,), None, 1e-8))

    # CUDA graph capture and replay (decode path), and determinism
    for h, m in ((4096, 8), (4096, 32), (8192, 8), (4096, 256)):
        w = weights[(h, "random")]
        x = make_rows(m, h, gen)
        out_ours = torch.empty_like(x)
        mod.rms_norm_torch_order(x, weight=w, eps=1e-5, out=out_ours)  # compile outside the capture
        torch.cuda.synchronize()
        g = torch.cuda.CUDAGraph()
        with torch.cuda.graph(g):
            mod.rms_norm_torch_order(x, weight=w, eps=1e-5, out=out_ours)
            out_ref = F.rms_norm(x, (h,), w, 1e-5)
        for _ in range(3):
            x.copy_(make_rows(m, h, gen))
            g.replay()
            torch.cuda.synchronize()
            t.check(f"graph replay H {h} M {m}", out_ours, out_ref)
        a = mod.rms_norm_torch_order(x, weight=w, eps=1e-5)
        b = mod.rms_norm_torch_order(x, weight=w, eps=1e-5)
        t.check(f"repeat H {h} M {m}", a, b)

    # predicate negatives: torch would not take the vectorized kernel, or the op does not support the shape
    base = torch.zeros(4 * 4096 + 8, dtype=torch.bfloat16, device="cuda")
    misaligned = base[2 : 2 + 4 * 4096].view(4, 4096)
    negatives = {
        "misaligned input (4-byte offset)": (misaligned, None),
        "non-contiguous input": (torch.zeros(4, 8192, dtype=torch.bfloat16, device="cuda")[:, :4096], None),
        "fp32 input": (torch.zeros(4, 4096, device="cuda"), None),
        "H 4100, not a multiple of 512": (torch.zeros(4, 4100, dtype=torch.bfloat16, device="cuda"), None),
        "H 16384 above the register budget": (torch.zeros(4, 16384, dtype=torch.bfloat16, device="cuda"), None),
        "fp32 weight": (torch.zeros(4, 4096, dtype=torch.bfloat16, device="cuda"), torch.ones(4096, device="cuda")),
        "3-D input": (torch.zeros(2, 2, 4096, dtype=torch.bfloat16, device="cuda"), None),
    }
    for label, (x, w) in negatives.items():
        if mod.can_use_rms_norm_torch_order(x, w):
            t.fail.append(f"predicate accepted: {label}")
            print("FAIL predicate accepted:", label)
    print(f"predicate negatives: {len(negatives)} checked")

    if args.module:
        from sglang.srt.layers.muse_spark import muse_spark_layers as ML

        assert hasattr(ML, "_rms_norm"), "--module needs f1.diff applied to the tree on PYTHONPATH"
        for h, cls, kw, eps in ((4096, ML.MuseSpark1xRMSNorm, dict(has_weight=True, zero_centered_gamma=True,
                                                                     residual_id=4), 1e-5),
                                (8192, ML.MuseSpark1xRMSNorm, dict(has_weight=False), 1e-5),
                                (8192, ML.MuseSpark1xRMSNormWithInputScale,
                                 dict(has_weight=True, is_post_norm=True, zero_centered_gamma=True,
                                      post_norm_gain_center_type="one", residual_id=4), 1e-8)):
            norm = cls(h, eps=eps, **kw).cuda().to(torch.bfloat16)
            if norm.weight is not None:
                with torch.no_grad():
                    norm.weight.copy_((torch.randn(h, generator=gen) * 0.05).to(torch.bfloat16))
                norm.precompute_effective_weight()
            for m in (1, 8, 32, 256, 2048):
                x = make_rows(m, h, gen)
                with torch.inference_mode():
                    got = norm(x)
                    weff = norm._get_effective_weight()
                    xin = weff * x if cls is ML.MuseSpark1xRMSNormWithInputScale and weff is not None else x
                    wref = None if cls is ML.MuseSpark1xRMSNormWithInputScale else weff
                    ref = F.rms_norm(xin, (h,), wref, eps).to(x.dtype)
                t.check(f"module {cls.__name__} H {h} M {m}", got, ref)
            # misaligned input goes down the torch path and must still match
            buf = torch.empty(8 * h + 2, dtype=torch.bfloat16, device="cuda")
            xm = buf[2:].view(8, h)
            xm.copy_(make_rows(8, h, gen))
            with torch.inference_mode():
                got = norm(xm)
                weff = norm._get_effective_weight()
                xin = weff * xm if cls is ML.MuseSpark1xRMSNormWithInputScale and weff is not None else xm
                wref = None if cls is ML.MuseSpark1xRMSNormWithInputScale else weff
                ref = F.rms_norm(xin, (h,), wref, eps).to(xm.dtype)
            t.check(f"module {cls.__name__} H {h} misaligned (torch path)", got, ref)

    print(f"RESULT: {t.n} comparisons, {len(t.fail)} failures -> {'BIT-IDENTICAL' if not t.fail else 'MISMATCH'}")
    if t.fail:
        print("\n".join(t.fail[:20]))
        print("If every failure is off by one ulp in rows of class 0-5, check FFMA vs FMUL+FADD in torch's SASS "
              "(NOTE.md, 'If the test fails').")
    sys.exit(1 if t.fail else 0)


if __name__ == "__main__":
    main()
