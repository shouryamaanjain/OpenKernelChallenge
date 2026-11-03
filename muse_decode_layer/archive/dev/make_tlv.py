"""Paired multi-variant H200 timeline probe: python dev/make_tlv.py src.py out.py 'VARS' 'SHAPES' [REPS]
VARS = python list of (label, {global: value}) knob settings (applied via the module globals before each capture);
SHAPES = comma list like v16f,v32f (shapes outside the list run only the first variant, i.e. the plain TL).
Each listed shape is profiled for every variant, interleaved REPS (default 2) rounds; lines print as 'TL<label> ...'.
The globals are restored to the first variant's values afterwards (the timed code = src's defaults if variant 0 is {})."""
import sys, ast, subprocess
src, out, vars_s, shapes_s = sys.argv[1:5]
reps = int(sys.argv[5]) if len(sys.argv) > 5 else 2
VARS = ast.literal_eval(vars_s)
assert VARS and all(isinstance(l, str) and isinstance(d, dict) for l, d in VARS)
tmp = out + ".tmp.py"
subprocess.check_call([sys.executable, "dev/make_tl.py", src, tmp], stdout=subprocess.DEVNULL)
s = open(tmp).read()
t0 = s.index("def _tl_probe(st):")
a = s.index("\n            s_ = torch.cuda.Stream()\n", t0) + 1
b = s.index("            del g, kc, vc, data\n", a)
block = s[a:b]
ind = "\n".join(("        " + l if l.strip() else l) for l in block.split("\n"))
keys = sorted({k for _, d in VARS for k in d})
hdr = (f"            _TLV = {VARS!r}\n"
       f"            _TLV_KEYS = {keys!r}\n"
       "            _tlv_save = {k_: globals()[k_] for k_ in _TLV_KEYS}\n"
       f"            _tlv_on = f\"{{lname}}{{layer[0]}}\" in {shapes_s.split(',')!r}\n"
       f"            for _tlv_r in range({reps} if _tlv_on else 1):\n"
       "                for _tlv_lab, _tlv_d in (_TLV if _tlv_on else _TLV[:1]):\n"
       "                    globals().update(_tlv_save); globals().update(_tlv_d)\n")
assert ind.count('print(f"TL {lname:3s} {layer:7s} span') == 1
ind = ind.replace('print(f"TL {lname:3s} {layer:7s} span', 'print(f"TL{_tlv_lab} {lname:3s} {layer:7s} span')
s = s[:a] + hdr + ind + "            globals().update(_tlv_save)\n" + s[b:]
open(tmp, "w").write(s)
subprocess.check_call([sys.executable, "dev/pystrip.py", tmp, out], stdout=subprocess.DEVNULL)
import os; os.remove(tmp)
s = open(out).read(); compile(s, out, "exec")
n = len(s.encode()); assert n < 1_000_000, n
print(out, n, "bytes")
