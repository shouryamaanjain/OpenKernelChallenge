"""Run the lab template's timeline printer for one traced build locally (H100). usage: python tools/it2local.py sub.py tag 'flags' [shapes] [M]"""
import sys, importlib.util, torch, fcntl, re
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('sub', sys.argv[1]); sub = importlib.util.module_from_spec(spec); spec.loader.exec_module(sub)
sub.TRACE = True
_ALLF = [f for f in sys.argv[3].split(',') if f]
sub.EXTRA_FLAGS = [f for f in _ALLF if not f.startswith('ONLY:')]
lab = open('/work/muse_moe_w4a16/tools/lab_template.py').read()
ns = {'torch': torch, '__name__': 'labt'}
exec(re.search(r'(_DIAG_COUNTS = \{.*?\n\}\n)', lab, re.S).group(1), ns)
shapes = sys.argv[4].split(',') if len(sys.argv) > 4 else None
if shapes:
    ns['_DIAG_COUNTS'] = {k: v for k, v in ns['_DIAG_COUNTS'].items() if k in shapes}
exec(re.search(r'(def _diag_inputs\(.*?"config": \{.*?\}\}\n)', lab, re.S).group(1), ns)
exec(re.search(r'(_JL_SEEDS = \{.*?\n)', lab, re.S).group(1), ns)
exec(re.search(r'(def _jl_inputs\(.*?)\n\n\ndef _lab_shapes', lab, re.S).group(1), ns)
exec(re.search(r'(def _lab_only\(tag\):.*?return None\n)', lab, re.S).group(1), ns)
if shapes:  # judge-like shapes are traced only when named: pass them as ONLY:
    ns['_JL_SEEDS'] = {k: v for k, v in ns['_JL_SEEDS'].items() if k in shapes}
src = re.search(r'(def _lab_timeline\(mod, state, flush, tag\):.*?)\n\ndef ', lab, re.S).group(1)
ns['_lab_call'] = lambda mod, data, state, rr=0: sub.kernel_fn(data, state)
ns['LAB_VARIANTS'] = [(sys.argv[2], _ALLF)]
ns['_LAB_KEY'] = []
exec(src, ns)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = sub.prepare(w)
import os
_G = int(os.environ.get("GRID", "0"))
if _G:
    st["own"]["grid"] = _G
    print("grid ->", _G, flush=True)
lk = open('/work/.gpu.lock', 'w'); fcntl.flock(lk, fcntl.LOCK_EX)
flush = torch.ones(64 << 20, dtype=torch.float32, device='cuda')
# optional 5th argument: the batch size whose bucket build is traced (A-only buckets for bs <= 32)
_M = int(sys.argv[5]) if len(sys.argv) > 5 else 0
ns['_lab_timeline'](sub._module(_M) if _M else sub._module(), st, flush, sys.argv[2])
