"""runlab_local with a judge-like memory pad allocated before prepare(): python scratch/runlab_pad.py sub.py pad_bytes"""
import sys, importlib.util, torch
sys.path.insert(0, '/work/muse_moe_w4a16')
import reference as ref
pad = torch.empty(int(sys.argv[2]), dtype=torch.uint8, device='cuda')
spec = importlib.util.spec_from_file_location('lab', sys.argv[1]); lab = importlib.util.module_from_spec(spec); spec.loader.exec_module(lab)
w = ref.generate_weights(ref.WEIGHTS_SEED, device='cuda')
st = lab.prepare(w)
torch.cuda.synchronize()
print('prepare done', flush=True)
