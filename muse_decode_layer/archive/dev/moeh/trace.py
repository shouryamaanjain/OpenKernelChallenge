"""moeh in-kernel trace (MH_TRACE: per-CTA globaltimer stamps), cold L2 (256 MB flush), graph replays.
usage: python trace.py LAYER.py case [reps]   (case: d16 d32 v16 v32 x32 t16)
Prints: start-up (entry -> PDL wait -> tables -> pack -> first weight TMA), per unit class (phase x npad) the median /
p90 of the unit's loop time (start -> loop end) and epilogue, the median gap before each unit (previous epilogue end ->
unit start), consumer-done quantiles, combine end, all in us from the earliest CTA entry."""
import os, sys, statistics, fcntl
sys.argv += [] if len(sys.argv) > 2 else ["v32"]
os.environ["MH_FLAGS"] = os.environ.get("MH_FLAGS", "") + " -DMH_TRACE"
os.environ["TAG"] = os.environ.get("TAG", "tr")
CASE = sys.argv[2]
REPS = int(sys.argv[3]) if len(sys.argv) > 3 else 5
sys.argv = [sys.argv[0], sys.argv[1], "none", CASE]
import importlib.util
here = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("mht", os.path.join(here, "test.py"))
# test.py runs its case loop at import with MODE none (no work): reuse its state and helpers
src = (open(os.path.join(here, "test.py")).read().replace('functions=["moeh_forward"]', 'functions=["moeh_forward", "moeh_trace"]')
       .replace("cpp_sources=moeh_src.MOEH_CPP", "cpp_sources=moeh_src.MOEH_CPP + '\\nvoid moeh_trace(torch::Tensor out);'"))
g = {"__name__": "mht", "__file__": os.path.join(here, "test.py")}
exec(compile(src, "test.py", "exec"), g)
torch = g["torch"]
x, ids, wts, ls = g["make_routing"](CASE)
T = x.shape[0]
o = torch.zeros((T, 4096), dtype=torch.bfloat16, device="cuda")
run = g["run_moeh"]
for _ in range(2):
    run(x, ids, wts, ls, o)
torch.cuda.synchronize()
gr = torch.cuda.CUDAGraph()
with torch.cuda.graph(gr):
    run(x, ids, wts, ls, o)
torch.cuda.synchronize()
tr = torch.zeros(132 * 256, dtype=torch.int64)
g["mh"].moeh_trace(tr)
lk = open("/work/.gpu.lock" if not os.environ.get("NOLOCK") else "/tmp/mh_nolock", "w")
cls_name = {0: "n8", 1: "n16", 2: "n32", 3: "n64", 4: "n128"}
seg = {}
starts, tabl, packs, tma0, cdone, comb, nunits = [], [], [], [], [], [], []
evs = []
for r in range(REPS):
    fcntl.flock(lk, fcntl.LOCK_EX)
    g["flush"].sum(); torch.cuda.synchronize()
    a_, b_ = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
    a_.record(); gr.replay(); b_.record(); torch.cuda.synchronize()
    fcntl.flock(lk, fcntl.LOCK_UN)
    evs.append(a_.elapsed_time(b_) * 1e3)
    g["mh"].moeh_trace(tr)
    v = tr.view(132, 256).tolist()
    t0 = min(row[0] & ~15 for row in v if row[0])
    us = lambda val: ((val & ~15) - t0) / 1000.0
    for row in v:
        if not row[0]:
            continue
        starts.append(us(row[1])); tabl.append(us(row[2])); packs.append(us(row[3])); tma0.append(us(row[7]))
        cdone.append(us(row[4])); comb.append(us(row[6]) if row[6] else float("nan"))
        n = row[5]; nunits.append(n)
        prev_end = us(row[2])
        for k in range(min(n, 80)):
            s_, le, ee = row[16 + 3 * k], row[17 + 3 * k], row[18 + 3 * k]
            kind = s_ & 15
            name = ("W13 " if kind < 8 else "W2  ") + cls_name[kind & 7]
            d = seg.setdefault(name, {"loop": [], "epi": [], "gap": []})
            d["loop"].append(us(le) - us(s_)); d["epi"].append(us(ee) - us(le)); d["gap"].append(us(s_) - prev_end)
            prev_end = us(ee)


def q(vals, f):
    vals = sorted(x for x in vals if x == x)
    return vals[min(len(vals) - 1, int(len(vals) * f))] if vals else float("nan")


print(f"== moeh trace {CASE} (T {T}): event {statistics.median(evs):.1f} us over {REPS} cold replays")
print(f"start-up (us from first entry, med / max): PDL wait {q(starts, .5):.2f}/{q(starts, 1):.2f}  tables {q(tabl, .5):.2f}/{q(tabl, 1):.2f}"
      f"  packed {q(packs, .5):.2f}/{q(packs, 1):.2f}  first TMA {q(tma0, .5):.2f}/{q(tma0, 1):.2f}")
for name in sorted(seg):
    d = seg[name]
    print(f"  {name}: n {len(d['loop']):5d}  loop med {q(d['loop'], .5):6.2f} p90 {q(d['loop'], .9):6.2f}  epi med {q(d['epi'], .5):5.2f} "
          f"p90 {q(d['epi'], .9):5.2f}  gap-before med {q(d['gap'], .5):5.2f} p90 {q(d['gap'], .9):5.2f}")
print(f"units per CTA min/med/max {min(nunits)}/{q(nunits, .5)}/{max(nunits)}; consumers done min {q(cdone, 0):.1f} med {q(cdone, .5):.1f} "
      f"max {q(cdone, 1):.1f}; combine end med {q(comb, .5):.1f} max {q(comb, 1):.1f} us")
