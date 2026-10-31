# local: o m=1 / m=8 / m=16 escape variants of rd (VE, VE+VEP, inline patch, escape-free diag) through the tuner
import importlib.util, sys, time
sys.path.insert(0, '/work/muse_bf16_proj')
import reference as ref
spec = importlib.util.spec_from_file_location('p', 'scratch/runs31/probe_rdtl2.py'); M = importlib.util.module_from_spec(spec); spec.loader.exec_module(M)
M._rd_timelines = lambda st, w: None
V = [('rd', 1, 2, 8, 1, 8388837), ('rd', 1, 2, 8, 1, 12583141), ('rd', 1, 2, 8, 1, 229), ('rd', 1, 2, 8, 1, 134217957)]
M.CANDS = {('o', 1): V, ('o', 8): V, ('pooler', 1): [('rd', 1, 1, 16, 1, 229), ('rd', 1, 1, 16, 1, 8389349), ('rd', 1, 1, 16, 1, 134217957)],
           ('qkv_gate', 1): [('rd', 1, 1, 16, 1, 8389221), ('rd', 1, 1, 16, 1, 229), ('rd', 1, 1, 16, 1, 134218341)]}
W = ref.generate_weights(ref.WEIGHTS_SEED)
for rep in range(2):
    st = M.prepare(W)
