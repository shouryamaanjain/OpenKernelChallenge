"""audit-bar forced-warp-skew test of the lookup apply kernel (a detector that does not depend on luck).

For one tree's dflash.py it builds instrumented copies of the module (written under variants/):
  bar|nobar  : the source as is | the tl.debug_barrier() line removed (positive control)
  key|walk   : warps 1..3 of every program sleep SKEW_NS (PTX nanosleep) right before loading best/second
               (the race the barrier closes) | right before loading the proposals row `walk`
               (the store-vs-walk race between the owner warp and the other warps)
  probe      : every thread adds (key < 0) to its own counter after the key load (128 counters per program),
               so a thread that read a cleared cell is counted directly, whatever the output shows.
Reference outputs come from the UNMODIFIED module on the same inputs. Inputs: stress8-style rings (periodic /
sparse / split) at bs 4 / 32, with the default constants (consensus where the tree has it) and the identity /
union setting.
  python3 skew_test.py TAG DFLASH_PY [iters] [skew_ns]
"""
import importlib.util
import os
import sys

import numpy as np
import torch

tag, path = sys.argv[1], sys.argv[2]
N = int(sys.argv[3]) if len(sys.argv) > 3 else 200
SKEW = int(sys.argv[4]) if len(sys.argv) > 4 else 20000
HERE = os.path.dirname(os.path.abspath(__file__))
VDIR = os.path.join(HERE, "variants")
os.makedirs(VDIR, exist_ok=True)
SRC = open(path).read()
BAR = "    tl.debug_barrier()\n"
assert SRC.count(BAR) == 1, "expected exactly one debug_barrier"
CONS = "FORK_AGREE" in SRC

ASM = (
    '"{ .reg .u32 sw; .reg .pred sp; mov.u32 sw, %tid.x; shr.u32 sw, sw, 5; setp.ne.u32 sp, sw, 0; '
    '@sp nanosleep.u32 ' + str(SKEW) + '; mov.u32 $0, 0; }"'
)


def skew_line(name, src_expr):
    return (f"    {name} = tl.inline_asm_elementwise({ASM}, \"=r,r\", [({src_expr}).to(tl.int32)], "
            f"dtype=tl.int32, is_pure=False, pack=1)\n")


def build(variant, where):
    s = SRC
    if variant == "nobar":
        s = s.replace(BAR, "")
    # probe pointer: extra trailing parameter of _apply_lookup and extra trailing launch argument
    if CONS:
        s = s.replace("    CONSENSUS: tl.constexpr = False,\n):", "    CONSENSUS: tl.constexpr = False,\n    probe=None,\n):", 1)
        s = s.replace("        second,\n        consensus,\n    )", "        second,\n        consensus,\n        PROBE,\n    )", 1)
    else:
        s = s.replace("    FORK_LIMIT: tl.constexpr,\n):", "    FORK_LIMIT: tl.constexpr,\n    probe=None,\n):", 1)
        s = s.replace("        fork_min,\n        fork_max,\n    )", "        fork_min,\n        fork_max,\n        PROBE,\n    )", 1)
    assert s.count("probe=None") == 1 and s.count("PROBE,") == 1, "signature/launch edit failed"
    probe = ("    tl.atomic_add(probe + tl.arange(0, 128), tl.full((128,), 0, tl.int32) + (key < 0).to(tl.int32), "
             "sem=\"relaxed\")\n")
    if where == "key":
        old = "    key = tl.load(best + row)\n"
        assert s.count(old) == 1
        new = skew_line("skew", "row") + "    key = tl.load(best + row + skew)\n"
        s = s.replace(old, new, 1)
        if CONS:
            old2 = "        key2 = tl.load(second + row)\n"
            assert s.count(old2) == 1
            s = s.replace(old2, "        key2 = tl.load(second + row + skew)\n", 1)
    else:
        old = "    walk = tl.load(proposal, j < SLOTS, other=0)\n"
        assert s.count(old) == 1
        new = skew_line("skew2", "b") + "    walk = tl.load(proposal + skew2, j < SLOTS, other=0)\n"
        s = s.replace(old, new, 1)
    # probe right before the first `if key < 0:` (after the store of -1 in both variants)
    anchor = "    if key < 0:\n        return\n"
    assert s.count(anchor) == 1
    s = s.replace(anchor, probe + anchor, 1)
    s = "PROBE = None\n" + s
    name = f"{tag}_{variant}_{where}"
    fp = os.path.join(VDIR, name + ".py")
    with open(fp, "w") as f:
        f.write(s)
    spec = importlib.util.spec_from_file_location("skew_" + name, fp)
    m = importlib.util.module_from_spec(spec)
    sys.modules["skew_" + name] = m
    spec.loader.exec_module(m)
    return m


def load_ref():
    spec = importlib.util.spec_from_file_location("ref_" + tag, path)
    m = importlib.util.module_from_spec(spec)
    sys.modules["ref_" + tag] = m
    spec.loader.exec_module(m)
    return m


REF = load_ref()
W, SLOTS = REF.W, 7
settings = {"default": {}}
if CONS:
    settings["identity"] = dict(fork_agree=REF.FORK_MAX, fork_split=REF.FORK_MAX)


def inputs(bs, hist):
    rng = np.random.default_rng(593 + bs)
    a = np.arange(bs) % SLOTS
    host_scores = rng.normal(0, 0.25, (bs, SLOTS, 16, 16)).astype(np.float32)
    host_scores[..., 0] += 12
    host_scores[np.arange(0, bs, 2), a[::2]] = 0
    if bs >= 3:
        host_scores[np.arange(1, bs, 4), a[1::4], 0] -= 9
    if hist == "periodic":
        rings = np.tile(np.arange(W, dtype=np.int32) % 4, (bs + 1, 1))
        expected_copy = rings[1:, :SLOTS]
    else:
        rings = rng.integers(100, 32000, size=(bs + 1, W), dtype=np.int32)
        rings[:, 300:316] = np.arange(16)
        rings[:, -16:] = rings[:, 300:316]
        if hist == "split":
            rings[:, 100:116] = np.arange(16)
            rings[:, 116:123] = rings[:, 316:323]
            rings[:, 118] += 1
        expected_copy = rings[1:, 316: 316 + SLOTS]
    walk = np.where(np.arange(SLOTS) < a[:, None], expected_copy, rng.integers(40000, 50000, size=(bs, SLOTS)))
    return rings, walk, host_scores


grand = {}
for variant in ("bar", "nobar"):
    for where in ("key", "walk"):
        M = build(variant, where)
        tot_rows = bad_calls = sub_rows = 0
        saw_neg = 0
        for bs in (4, 32):
            for hist in ("periodic", "sparse", "split"):
                rings, walk, host_scores = inputs(bs, hist)
                pool = torch.from_numpy(rings).cuda()
                rows = torch.arange(1, bs + 1, device="cuda")
                anchors = rows.new_full((bs, SLOTS + 1), W - 1)[:, 0]
                scores = torch.from_numpy(host_scores).cuda()
                greedy = torch.ones(bs, dtype=torch.uint8, device="cuda")
                staged = torch.from_numpy(walk).cuda()
                for sname, kw in settings.items():
                    best_shape = (2, bs + 1) if CONS else (bs + 1,)
                    best_r = pool.new_full(best_shape, -1)
                    out_r = staged.clone()
                    REF.substitute_lookup(pool, rows, anchors, best_r, out_r, greedy, scores, **kw)
                    ref = out_r.cpu().numpy()
                    nsub = int((ref != walk).any(1).sum())
                    best = pool.new_full(best_shape, -1)
                    out = staged.clone()
                    probe = torch.zeros((bs, 128), dtype=torch.int32, device="cuda")
                    M.PROBE = probe
                    bad = 0
                    for it in range(N):
                        out.copy_(staged)
                        probe.zero_()
                        M.substitute_lookup(pool, rows, anchors, best, out, greedy, scores, **kw)
                        o = out.cpu().numpy()
                        bad += not np.array_equal(o, ref)
                        saw_neg += int(probe.sum().item())
                    assert (best.cpu().numpy() == -1).all(), "best not reset"
                    tot_rows += N * bs
                    sub_rows += N * nsub
                    bad_calls += bad
                    print(f"{tag} {variant:5s} skew@{where:4s} bs {bs:2d} {hist:8s} {sname:8s}: substituted rows/call {nsub:2d}"
                          f" | wrong calls {bad:4d}/{N}", flush=True)
        grand[(variant, where)] = (tot_rows, sub_rows, bad_calls, saw_neg)
        print(f"== {tag} {variant} skew@{where}: rows {tot_rows}, substituted-row executions {sub_rows}, "
              f"wrong calls {bad_calls}, threads that read a cleared key {saw_neg}", flush=True)
print("SUMMARY", tag, {f"{k[0]}/{k[1]}": v for k, v in grand.items()})
