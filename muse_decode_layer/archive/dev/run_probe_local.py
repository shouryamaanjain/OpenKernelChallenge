"""Run a probe file's prepare() locally (its AB / TL probe prints at the end of prepare), under the GPU lock.
usage: python run_probe_local.py probe.py"""
import os, sys
sys.path.insert(0, "/work/harness")
from run import Impl, load_module, gpu_lock  # noqa
pdir = "/work/muse_decode_layer"
sys.path.insert(0, pdir)
ref = load_module(os.path.join(pdir, "reference.py"), "reference")
_g = ref.generate_weights
ref.generate_weights = lambda seed, device="cuda", router_seed=None: _g(seed, device=device, router_seed=7566792160692502263)
weights = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
lock = gpu_lock(); lock.__enter__()
impl = Impl(os.path.abspath(sys.argv[1]), "impl", weights)
