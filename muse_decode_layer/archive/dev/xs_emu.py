"""External-MoE stamp probe under H200 per-SM bandwidth emulation: the xs296 probe file, prepare() with its probe
skipped, then the probe at grid G (92 = the H200's ~36 GB/s per SM on the H100) and at 132, same process.
usage: python dev/xs_emu.py sub_xs296.py [shapes, default v16s,v32s]   (takes the GPU lock for the probe part)"""
import sys, os, fcntl, importlib.util
sys.path.insert(0, "/work/muse_decode_layer"); sys.path.insert(0, "/work/harness")
import run as H
import dev.run_judge  # noqa  (judge-like router seed)
ref = H.load_module("/work/muse_decode_layer/reference.py", "reference")
w = ref.generate_weights(ref.WEIGHTS_SEED, device="cuda")
spec = importlib.util.spec_from_file_location("lay", sys.argv[1]); L = importlib.util.module_from_spec(spec); spec.loader.exec_module(L)
shapes = sys.argv[2] if len(sys.argv) > 2 else "v16s,v32s"
probe = L._xs_probe
L._xs_probe = lambda st: None
st = L.prepare(w)
src = open(sys.argv[1]).read()
lk = open("/work/.gpu.lock", "w"); fcntl.flock(lk, fcntl.LOCK_EX)
keep = L._xmoe_run
L._xmoe_run = L._xs_run
for g in (92, 132, 92):
    st["xmoe"]["grid"] = g
    print(f"== grid {g}", flush=True)
    probe(st)
L._xmoe_run = keep
