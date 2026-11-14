"""CPU self-test of experts_d2_cases.py (no GPU: fake modules). Checks:
1. the plan arithmetic against a brute-force item emulation of pack_item's pass formula and the loader's block;
2. the orchestration: a clean run passes; an injected NaN row, a finite wrong row, and a delayed build that does not
   delay each fail with a readable note.
Run in okc-serve with the GPU hidden: CUDA_VISIBLE_DEVICES= python -I mock_run.py"""
import importlib.util
import io
import sys
import time
import zlib
from contextlib import redirect_stdout
from types import SimpleNamespace

import numpy as np
import torch

spec = importlib.util.spec_from_file_location("d2c", "/work/serving/research/b29/experts_d2_cases.py")
M = importlib.util.module_from_spec(spec)
spec.loader.exec_module(M)


# ---- 1. arithmetic: brute force over items, with the kernel's own formulas
def brute(counts, G):
    order = sorted((e for e in range(32) if counts[e] > 0), key=lambda e: (-int(counts[e]), e))
    w = [e for e in order if counts[e] >= 9]
    xpre = np.concatenate([[0], np.cumsum([64 * int(counts[e]) for e in w], dtype=np.int64)]).astype(np.int64)
    total = int(xpre[-1])
    rounds = (total + G * 32 - 1) // (G * 32)
    per_block = (rounds + 31) // 32
    i = np.arange(total)
    o = np.searchsorted(xpre, i, side="right") - 1  # wfind
    r = i - xpre[o]
    t = r >> 6
    cnt = np.array([int(counts[e]) for e in w])[o]
    P = (cnt + 127) // 128
    ps = ((t + 1) * P + cnt - 1) // cnt - 1  # pack_item's pass of route t
    blk_of_item = (i // (G * 32)) // per_block  # the block whose release covers this item (any CTA)
    out = {}
    for oo, e in enumerate(w):
        sel = o == oo
        for p in np.unique(ps[sel]):
            s2 = sel & (ps == p)
            out[(e, int(p))] = (int(i[s2].max()), int(blk_of_item[s2].max()))
    return out


checked = 0
for G in (132, 1, 2, 8, 133):
    for name, ids, focus in M.build_cases(G, G in (132, 133)):
        for c in M.launches_of(ids)[0]:
            pl = M.plan_launch(c, G)
            b = brute(c, G)
            assert len(b) == len(pl.passes), (name, G)
            for p in pl.passes:
                # loader: blk = last / (32 G) / per_block must be the latest block holding any of the pass's items
                assert b[(p.e, p.ps)] == (p.last, p.blk), (name, G, p)
                checked += 1
print(f"1. arithmetic: {checked} passes agree with the brute-force item emulation (G = 132, 1, 2, 8, 133)")


# ---- 2. orchestration with fake modules
class Fake:
    def __init__(self, n, mode=""):
        self.n, self.mode = n, mode

    def forward(self, x, ids, w, table, *rest):
        out, G = rest[-3], rest[-1]
        loc = ((ids >= 0) & (ids < 32)).float()
        out.copy_((x.float() * (w * loc).sum(1, keepdim=True)).bfloat16())
        if self.n and self.mode != "no-delay":
            rounds = sum(M.plan_launch(c, G).rounds for c in M.launches_of(ids.numpy())[0])
            time.sleep(rounds * self.n * 1e-9)
        if self.mode == "nan" and loc.sum() > 0:
            out[int(loc.sum(1).argmax())] = float("nan")
        if self.mode == "wrong" and loc.sum() > 0:
            out[int(loc.sum(1).argmax())] += 1


def env_with(mode_for):
    def forward(mod, scr, G, x, ids, w):
        out = torch.empty_like(x)
        t0 = time.perf_counter()
        mod.forward(x, ids, w, None, None, out, 0, G)
        return out, time.perf_counter() - t0

    def inputs(name, ids_np):
        g = torch.Generator().manual_seed(zlib.crc32(name.encode()))
        T = ids_np.shape[0]
        x = torch.randn((T, 64), generator=g).bfloat16()
        w = torch.rand((T, 8), generator=g) + 0.1
        return x, torch.from_numpy(ids_np).int(), (w / w.sum(-1, keepdim=True))

    mods = [("normal", Fake(0), 0)] + [(f"delay {n}", Fake(n, mode_for(n)), n) for n in (2000, 20000)]
    return SimpleNamespace(torch=torch, sms=132, scratch=lambda: None, mods=mods, forward=forward, inputs=inputs,
                           device="mock", free=lambda: None)


def run(mode_for, extra=()):
    args = M.parse(["--reps", "2", "--grids", "sms,8", *extra])
    buf = io.StringIO()
    with redirect_stdout(buf):
        ok = M.run(args, env_with(mode_for))
    return ok, buf.getvalue()


ok, text = run(lambda n: "")
assert ok and text.rstrip().endswith("RESULT: PASS"), text
lines = [l for l in text.splitlines() if l.startswith("[G=")]
assert all(l.endswith("| PASS") for l in lines) and len(lines) == 22, len(lines)
print(f"2a. clean run: {len(lines)} case lines, RESULT: PASS; e.g.\n    {lines[6][:300]}")
print("    " + [l for l in text.splitlines() if l.startswith("cross-grid")][0])
ok, text = run(lambda n: "nan" if n == 20000 else "", ["--cases", "over"])
assert not ok and "non-finite rows" in text and "FAIL" in text, text
print("2b. NaN row in the delayed build:\n    " + "\n    ".join(l[:260] for l in text.splitlines()[1:4]))
ok, text = run(lambda n: "wrong" if n == 2000 else "", ["--cases", "8,185"])
assert not ok and "finite rows differ" in text, text
print("2c. finite wrong row:\n    " + "\n    ".join(l[:260] for l in text.splitlines()[1:3]))
ok, text = run(lambda n: "no-delay", ["--cases", "8,185"])
assert not ok and "is d2_test_delay.diff applied" in text, text
print("2d. delayed build that does not delay:\n    " + "\n    ".join(l[:260] for l in text.splitlines()[1:4]))
print("SELFTEST OK")
