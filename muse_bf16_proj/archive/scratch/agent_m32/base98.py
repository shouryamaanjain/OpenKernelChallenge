# baselines: the v98 submission's own kernels for chosen candidates (sub_v98.prepare with CANDS replaced)
import importlib.util, sys
ROOT = '/work/muse_bf16_proj'
PICKS = {
    ('qkv_gate', 32): [('wq', 32, 1, 3, 16, 12, 1, 4, 1)],
    ('pooler', 32): [('wq', 32, 1, 2, 12, 12, 1, 4, 1)],
    ('unpooler', 32): [('wq', 32, 1, 1, 3, 8, 1, 4, 1, 0, 0, 0, 2)],
    ('o', 32): [('ol', 32)],
    ('qkv_gate', 16): [('rd', 2, 1, 4, 4, 8438883)],
    ('pooler', 16): [('rd', 2, 2, 8, 1, 8388721)],
    ('unpooler', 16): [('rd', 2, 2, 4, 1, 8388657)],
    ('o', 16): [('rd', 2, 1, 4, 1, 8389731)],
}


def load(W, keys, sub_path=ROOT + '/sub_v98.py'):
    """returns run(layer, m, x, out) using the v98 pick of (layer, m); keys = list of (layer, m)."""
    spec = importlib.util.spec_from_file_location('sub98b', sub_path)
    sub = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(sub)
    sub.CANDS = {k: PICKS[k] for k in keys}
    st = sub.prepare(W)

    def run(layer, m, x, out):
        sub._run(st, layer, PICKS[(layer, m)][0], x, out)
    return run
