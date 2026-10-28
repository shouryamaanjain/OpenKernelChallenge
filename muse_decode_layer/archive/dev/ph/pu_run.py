"""wgemm phase stamps (dev/ph/build_ph.py build): per scored case, the o-proj's (kind 0) and the T <= 8 unpooler's
(kind 1) phases relative to the predecessor's last CTA exit (attention / MoE). usage: ph_run.py build.py idx[,idx]"""
import os, sys, json
sys.path.insert(0, "/work/harness")
from run import Impl, capture, flush_l2, gen, gpu_lock, load_module  # noqa
import torch
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
_g = ref.generate_weights
ref.generate_weights = lambda seed, device="cuda", router_seed=None: _g(seed, device=device, router_seed=7566792160692502263)
cases = json.load(open(os.path.join(pdir, "cases.json")))["benchmarks"]
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
M = impl.mod
buf = torch.zeros(65536 * 4, dtype=torch.int64)
ph = torch.zeros(2 * 132 * 8, dtype=torch.int64)
pu = torch.zeros(2 * 2 * 132 * 16, dtype=torch.int64)
NREP = int(os.environ.get("PH_REP", "5"))


def events(mod, p):
    fn = getattr(mod, p + "_events", None)
    if fn is None:
        return []
    fn(buf)
    v = buf.view(65536, 4)
    n = int((v[:, 0] > 0).sum())
    return [tuple(int(x) for x in v[i].tolist()) for i in range(n)]


def mods():
    out = [("uk", M._uk_mod()), ("at", M._attn_mod()), ("mn", M._load())]
    for k, b in list(M._moe_builds.items()):
        out.append(("mo", b))
    for k, b in list(M._m8_builds.items()):
        out.append(("m8", b))
    return out


q = lambda v, f: v[min(len(v) - 1, int(f * len(v)))]
configs = sys.argv[3].split(";") if len(sys.argv) > 3 else [""]
defaults = {}
for cfg in configs:
  for k, v in defaults.items():
    setattr(M, k, v)
  for kv in [x for x in cfg.split(",") if x.strip()]:
    k, v = kv.split("=")
    k = k.strip()
    if k not in defaults:
      defaults[k] = getattr(M, k)
    setattr(M, k, int(v))
  for idx in [int(x) for x in sys.argv[2].split(",")]:
      case = cases[idx]
      data = gen(ref, case, weights, seed=case.get("seed", 1))
      T = case["batch"] * case.get("q_len", 1)
      print(f"== [{cfg or 'defaults'}] {case['load']} {case['layer']} (T {T})", flush=True)
      acc = {}
      with gpu_lock():
          g, _ = capture(impl, data)
          for _ in range(3):
              g.replay()
          torch.cuda.synchronize()
          for p, mod in mods():
              events(mod, p)
          for r in range(NREP):
              flush_l2(); g.replay(); torch.cuda.synchronize()
              ev = {}
              for p, mod in mods():
                  ev.setdefault(p, []).extend(events(mod, p))
              M._load().mn_ph(ph)
              P = ph.view(2, 132, 8)
              M._load().mn_pu(pu)
              PU = pu.view(2, 2, 132, 16)
              # predecessors: attention = last 'at' event exit; moe = last mo/m8 kernel 0 exit
              at_end = max(e[1] for e in ev.get("at", [])) if ev.get("at") else None
              moe = [e for e in ev.get("m8", []) + ev.get("mo", []) if e[2] == 0]
              moe_end = max(e[1] for e in moe) if moe else None
              # mn kernel ids: 0 wgemm, 2 bnd4
              mn = ev.get("mn", [])
              for kind, pred in ((0, at_end), (1, moe_end)):
                  if pred is None:
                      continue
                  rows = P[kind]
                  ok = (rows[:, 0] > pred - 2_000_000) & (rows[:, 0] < pred + 2_000_000)   # CTAs of this replay's launch
                  if int(ok.sum()) == 0:
                      continue   # this kind did not run in this replay
                  for ui in range(12):
                      for which, nm2 in ((0, "unit landed"), (1, "unit issued")):
                          col = PU[which, kind][ok][:, ui]
                          v = sorted(float(x - pred) / 1e3 for x in col.tolist() if x > pred - 2_000_000)
                          if len(v) > 10:
                              acc.setdefault((kind, f"{nm2} {ui:2d}"), []).append((q(v, 0), q(v, .5), q(v, 1)))
                  for k, nm in ((0, "entry"), (1, "wait"), (2, "data0"), (3, "lastflush"), (4, "drained")):
                      v = sorted(float(x - pred) / 1e3 for x in rows[ok][:, k].tolist() if x > pred - 2_000_000)
                      if v:
                          acc.setdefault((kind, nm), []).append((q(v, 0), q(v, .5), q(v, 1)))
                  # the next bnd4 (kid 2) after this kernel: entry / exit relative to pred
                  nb = sorted([e for e in mn if e[2] == 2 and e[0] > pred - 1_000_000], key=lambda e: e[0])
                  if nb:
                      f0 = nb[0][0]
                      grp = [e for e in nb if e[0] < f0 + 3_000_000]
                      acc.setdefault((kind, "bnd4 entry/exit"), []).append(
                          (min(e[0] for e in grp - pred) if False else (min(e[0] for e in grp) - pred) / 1e3,
                           (max(e[1] for e in grp) - pred) / 1e3, 0.0))
      for (kind, nm), lst in sorted(acc.items()):
          med = [sorted(x[i] for x in lst)[len(lst) // 2] for i in range(3)]
          print(f"  {'o-proj' if kind == 0 else 'unpooler':8s} {nm:16s} min {med[0]:7.2f} med {med[1]:7.2f} max {med[2]:7.2f}  (us after predecessor's last exit; median of {len(lst)} replays)", flush=True)
