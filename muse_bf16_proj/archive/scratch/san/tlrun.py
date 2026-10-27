# run a timeline/sweep probe's prepare() (tuning + [TL] timelines) directly; wrap in flock /work/.gpu.lock
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_bf16_proj')
spec = importlib.util.spec_from_file_location("pm", sys.argv[1])
pm = importlib.util.module_from_spec(spec); spec.loader.exec_module(pm)
import reference as ref
W = ref.generate_weights(ref.WEIGHTS_SEED)
st = pm.prepare(W)
print("choice", st["choice"])
