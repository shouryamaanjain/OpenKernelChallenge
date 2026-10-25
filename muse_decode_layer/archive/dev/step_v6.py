import sys, torch
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
from run import load_module, gen
ref = load_module("/work/muse_decode_layer/reference.py", "reference")
sub = load_module(sys.argv[1], "sub")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
st = sub.prepare(w)
case = dict(batch=1, ctx=10, layer="sliding")
d = gen(ref, case, w, seed=9000)
ext = sub._load()
orig = {}
for name in ["gemv", "qk_prep", "attn_decode", "attn_combine", "norm_gate", "boundary1", "routing", "prenorm_zero", "moe_up", "silu_mul", "moe_down", "moe_finalize", "boundary2"]:
    f = getattr(ext, name)
    def wrap(*a, _f=f, _n=name):
        r = _f(*a)
        torch.cuda.synchronize()
        print("ok", _n, flush=True)
        return r
    orig[name] = wrap
class E:
    def __getattr__(self, k): return orig.get(k, getattr(ext, k))
sub._ext = E()
sub._load = lambda: sub._ext
out = sub.kernel_fn(d, st)
torch.cuda.synchronize()
print("done")
