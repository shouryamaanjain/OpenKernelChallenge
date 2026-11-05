"""Run a lab file's prepare() locally (all variants) to catch crashes before spending an H200 check.
usage: python tools/runlab_local.py sub_labNN.py"""
import sys, importlib.util, fcntl
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
spec = importlib.util.spec_from_file_location('lab', sys.argv[1]); lab = importlib.util.module_from_spec(spec); spec.loader.exec_module(lab)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = lab.prepare(w)
print('prepare done', flush=True)
