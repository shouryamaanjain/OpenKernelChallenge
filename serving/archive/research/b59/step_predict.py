"""Model S / model L predictions for b58/launch_step_bench.py's sweep (same windows, rank and trimming), CPU."""
import ast
import sys

import numpy as np

sys.path.insert(0, "/work/serving/research/b58")
import plan_sim as ps  # noqa: E402

src = open("/work/serving/research/b58/launch_step_bench.py").read()
fn = [n for n in ast.parse(src).body if isinstance(n, ast.FunctionDef) and n.name == "trimmed"][0]
ns = {"np": np, "L": 32, "R": 8}
exec(compile(ast.Module([fn], []), "f", "exec"), ns)
f = np.load("/work/serving/research/b58/expert_class_features.npz")
t = f["t"]
X = np.column_stack([np.ones(len(t)), f["wcost_units"], f["a_units"], f["launches"], f["is16"]])
coef, *_ = np.linalg.lstsq(X, t, rcond=None)
XL = np.column_stack([np.ones(len(t)), f["rows"], np.ceil(f["rows"] / 8185), f["is16"]])
cl, *_ = np.linalg.lstsq(XL, t, rcond=None)
routes = np.load("/work/serving/rig/real/analysis/routes_prompt_night1.npy", mmap_mode="r")
for T, targets in ((16384, list(range(15770, 17000, 60)) + [16360, 16370, 16380, 16400]),
                   (8192, list(range(7600, 8800, 60)) + [8175, 8185, 8195, 8215])):
    s0 = {16384: 120000, 8192: 60000}[T]
    win = np.asarray(routes[s0 : s0 + T, 30, :]).astype(np.int64)
    rank = max(range(8), key=lambda r: int((win // 32 == r).sum()))
    m = ps.Model(tuple(coef), float(T == 16384))
    rows = []
    for target in sorted(set(targets)):
        ids = ns["trimmed"](win, rank, target)
        local = ids // 32 == rank
        n = int(local.sum())
        if n != target:
            continue
        per = local.sum(1)
        first = np.cumsum(per) - per
        launch = first // 8185
        tok = np.repeat(np.arange(T), per)
        e = ids[local] % 32
        lt = launch[tok]
        nl = int(lt.max()) + 1
        C = np.bincount(lt * 32 + e, minlength=nl * 32).reshape(nl, 32)
        w, a, act = ps.work(C)
        tS = m.own(w, a, act)
        tL = cl[0] + cl[1] * n + cl[2] * act + cl[3] * float(T == 16384)
        rows.append((n, act, tS, tL, int((C[-1] > 0).sum())))
    print(f"T={T}, rank {rank}: rows, launches, model S us, model L us, experts touched by the last launch")
    for r in rows:
        print(f"  {r[0]:6d} {r[1]}  S {r[2]:7.1f}  L {r[3]:7.1f}  last-launch experts {r[4]}")
    a = np.array(rows, dtype=float)
    for name, col in (("S", 2), ("L", 3)):
        Xs = np.column_stack([np.ones(len(a)), a[:, 0], a[:, 1]])
        c, *_ = np.linalg.lstsq(Xs, a[:, col], rcond=None)
        print(f"  the bench's own fit applied to model {name}: {c[0]:.0f} us + {c[1] * 1e3:.1f} ns x rows + {c[2]:.0f} us per launch")
